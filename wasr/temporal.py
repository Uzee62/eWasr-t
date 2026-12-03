# """eWaSR-T: eWaSR (ResNet-18) with the WaSR-T Temporal Context Module (TCM).

# The TCM is adapted from https://github.com/lojzezust/WaSR-T (wasr_t/layers.py).
# It is applied to the deepest backbone feature ('out', 512 ch for ResNet-18) and
# returns a feature map with the same number of channels, so the unchanged
# eWaSR decoder can consume it.

# Two TCM variants:
#   mode="concat"   : original WaSR-T design, out = cat[agg, last-frame embedding].
#                     Randomly initialised -> eWaSR decoder weights no longer match
#                     the feature distribution, so a real fine-tune is needed.
#   mode="residual" : out = feat + proj(agg), with proj zero-initialised.
#                     (Not from the paper.) At init the model equals plain eWaSR,
#                     so eWaSR weights can be fine-tuned into a temporal model.
# """
# from collections import OrderedDict
# import contextlib

# import torch
# from torch import nn
# from torchvision.models.resnet import resnet18

# from .decoders import EWaSRDecoder
# from .utils import IntermediateLayerGetter


# def _time_independent(module, x):
#     B, T, *S = x.shape
#     y = module(x.contiguous().view(B * T, *S))
#     _, *S2 = y.shape
#     return y.contiguous().view(B, T, *S2)


# class TemporalContextModule(nn.Module):
#     def __init__(self, in_features, hist_len=5, mode="residual", sequential=False):
#         super().__init__()
#         assert mode in ("concat", "residual")
#         self.mode = mode
#         self.hist_len = hist_len
#         mid = in_features // 2
#         self.conv_in = nn.Conv2d(in_features, mid, 1)
#         self.conv_agg = nn.Conv3d(mid, mid, (hist_len + 1, 3, 3), padding=(0, 1, 1))
#         if mode == "residual":
#             self.proj = nn.Conv2d(mid, in_features, 1)
#             nn.init.zeros_(self.proj.weight)
#             nn.init.zeros_(self.proj.bias)
#         self._is_sequential = sequential
#         self._mem = None

#     # --- state / mode handling (same API as WaSR-T) ---
#     def clear_state(self):
#         self._mem = None

#     def sequential(self):
#         self._is_sequential, self._mem = True, None
#         return self

#     def unrolled(self):
#         self._is_sequential, self._mem = False, None
#         return self

#     def _aggregate(self, feat, hist_volume):
#         agg = self.conv_agg(hist_volume.permute(0, 2, 1, 3, 4)).squeeze(2)
#         if self.mode == "concat":
#             return torch.cat([agg, hist_volume[:, -1]], 1)
#         return feat + self.proj(agg)

#     def forward(self, feat, feat_mem=None):
#         if self._is_sequential:
#             assert feat.size(0) == 1, "Batch size must be 1 in sequential mode."
#             f_in = self.conv_in(feat)
#             if self._mem is None:
#                 self._mem = f_in.unsqueeze(1).repeat(1, self.hist_len, 1, 1, 1)
#             vol = torch.cat([self._mem, f_in.unsqueeze(1)], 1)
#             self._mem = vol[:, 1:]
#             return self._aggregate(feat, vol)
#         vol = torch.cat([feat_mem, feat.unsqueeze(1)], 1)
#         vol = _time_independent(self.conv_in, vol)
#         return self._aggregate(feat, vol)


# class EWaSRT(nn.Module):
#     """eWaSR + TCM. Input dict: 'image' (B,3,H,W) and, unrolled mode only,
#     'hist_images' (B,T,3,H,W) ordered oldest -> newest."""

#     def __init__(self, backbone, decoder, tcm, backbone_grad_steps=2, sequential=False):
#         super().__init__()
#         self.backbone, self.decoder, self.tcm = backbone, decoder, tcm
#         self.backbone_grad_steps = backbone_grad_steps
#         self._is_sequential = sequential

#     def forward(self, x):
#         f = self.backbone(x["image"])
#         if self._is_sequential:
#             out = self.tcm(f["out"])
#         else:
#             hist = x["hist_images"]
#             T = hist.shape[1]
#             outs = []
#             for i in range(T):
#                 # same trick as WaSR-T: gradients only through the last few steps
#                 use_grad = i >= T - self.backbone_grad_steps + 1
#                 ctx = contextlib.nullcontext() if use_grad else torch.no_grad()
#                 with ctx:
#                     outs.append(self.backbone(hist[:, i])["out"])
#             out = self.tcm(f["out"], torch.stack(outs, 1))
#         seg = self.decoder(out, f["aux"], f["skip2"], f["skip1"], None)
#         return OrderedDict([("out", seg), ("aux", f["aux"])])

#     def sequential(self):
#         self._is_sequential = True
#         self.tcm.sequential()
#         return self

#     def unrolled(self):
#         self._is_sequential = False
#         self.tcm.unrolled()
#         return self

#     def clear_state(self):
#         self.tcm.clear_state()


# def ewasr_t_resnet18(num_classes=3, hist_len=5, mode="residual", pretrained_backbone=True,
#                      ewasr_weights=None, mixer="CCCCSS", enricher="SS", **kwargs):
#     bb = resnet18(pretrained=pretrained_backbone)
#     bb = IntermediateLayerGetter(bb, return_layers={
#         "layer4": "out", "layer1": "skip1", "layer2": "skip2", "layer3": "aux"})
#     decoder = EWaSRDecoder(num_classes=num_classes, ch=512, imu=False, mixer=mixer,
#                            enricher=enricher, ch_sim=256, project=False)
#     tcm = TemporalContextModule(512, hist_len=hist_len, mode=mode)
#     model = EWaSRT(bb, decoder, tcm, **kwargs)
#     if ewasr_weights is not None:  # initialise from released eWaSR (no-IMU) weights
#         sd = torch.load(ewasr_weights, map_location="cpu")
#         sd = sd.get("model", sd)
#         missing, unexpected = model.load_state_dict(sd, strict=False)
#         print("missing (expected: tcm.*):", [k for k in missing if not k.startswith("tcm.")] or "none besides tcm")
#         print("unexpected:", unexpected)
#     return model


"""eWaSR-T: eWaSR (ResNet-18) with the WaSR-T Temporal Context Module (TCM).

The TCM is adapted from https://github.com/lojzezust/WaSR-T (wasr_t/layers.py).
It is applied to the deepest backbone feature ('out', 512 ch for ResNet-18) and
returns a feature map with the same number of channels, so the unchanged
eWaSR decoder can consume it.

Two TCM variants:
  mode="concat"   : original WaSR-T design, out = cat[agg, last-frame embedding].
                    Randomly initialised -> eWaSR decoder weights no longer match
                    the feature distribution, so a real fine-tune is needed.
  mode="residual" : out = feat + proj(agg), with proj zero-initialised.
                    (Not from the paper.) At init the model equals plain eWaSR,
                    so eWaSR weights can be fine-tuned into a temporal model.
"""
from collections import OrderedDict
import contextlib

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet18

from .decoders import EWaSRDecoder
from .layers import AttentionRefinementModule, FeatureFusionModule, ASPPv2
from .utils import IntermediateLayerGetter


def _time_independent(module, x):
    B, T, *S = x.shape
    y = module(x.contiguous().view(B * T, *S))
    _, *S2 = y.shape
    return y.contiguous().view(B, T, *S2)


class TemporalContextModule(nn.Module):
    def __init__(self, in_features, hist_len=5, mode="residual", sequential=False):
        super().__init__()
        assert mode in ("concat", "residual")
        self.mode = mode
        self.hist_len = hist_len
        mid = in_features // 2
        self.conv_in = nn.Conv2d(in_features, mid, 1)
        self.conv_agg = nn.Conv3d(mid, mid, (hist_len + 1, 3, 3), padding=(0, 1, 1))
        if mode == "residual":
            self.proj = nn.Conv2d(mid, in_features, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        self._is_sequential = sequential
        self._mem = None

    # --- state / mode handling (same API as WaSR-T) ---
    def clear_state(self):
        self._mem = None

    def sequential(self):
        self._is_sequential, self._mem = True, None
        return self

    def unrolled(self):
        self._is_sequential, self._mem = False, None
        return self

    def _aggregate(self, feat, hist_volume):
        agg = self.conv_agg(hist_volume.permute(0, 2, 1, 3, 4)).squeeze(2)
        if self.mode == "concat":
            return torch.cat([agg, hist_volume[:, -1]], 1)
        return feat + self.proj(agg)

    def forward(self, feat, feat_mem=None):
        if self._is_sequential:
            assert feat.size(0) == 1, "Batch size must be 1 in sequential mode."
            f_in = self.conv_in(feat)
            if self._mem is None:
                self._mem = f_in.unsqueeze(1).repeat(1, self.hist_len, 1, 1, 1)
            vol = torch.cat([self._mem, f_in.unsqueeze(1)], 1)
            self._mem = vol[:, 1:]
            return self._aggregate(feat, vol)
        vol = torch.cat([feat_mem, feat.unsqueeze(1)], 1)
        vol = _time_independent(self.conv_in, vol)
        return self._aggregate(feat, vol)


class EWaSRT(nn.Module):
    """eWaSR + TCM. Input dict: 'image' (B,3,H,W) and, unrolled mode only,
    'hist_images' (B,T,3,H,W) ordered oldest -> newest."""

    def __init__(self, backbone, decoder, tcm, backbone_grad_steps=2, sequential=False):
        super().__init__()
        self.backbone, self.decoder, self.tcm = backbone, decoder, tcm
        self.backbone_grad_steps = backbone_grad_steps
        self._is_sequential = sequential

    def forward(self, x):
        f = self.backbone(x["image"])
        if self._is_sequential:
            out = self.tcm(f["out"])
        else:
            hist = x["hist_images"]
            T = hist.shape[1]
            outs = []
            for i in range(T):
                # same trick as WaSR-T: gradients only through the last few steps
                use_grad = i >= T - self.backbone_grad_steps + 1
                ctx = contextlib.nullcontext() if use_grad else torch.no_grad()
                with ctx:
                    outs.append(self.backbone(hist[:, i])["out"])
            out = self.tcm(f["out"], torch.stack(outs, 1))
        seg = self.decoder(out, f["aux"], f["skip2"], f["skip1"], None)
        return OrderedDict([("out", seg), ("aux", f["aux"])])

    def sequential(self):
        self._is_sequential = True
        self.tcm.sequential()
        return self

    def unrolled(self):
        self._is_sequential = False
        self.tcm.unrolled()
        return self

    def clear_state(self):
        self.tcm.clear_state()


def ewasr_t_resnet18(num_classes=3, hist_len=5, mode="residual", pretrained_backbone=True,
                     ewasr_weights=None, mixer="CCCCSS", enricher="SS", **kwargs):
    bb = resnet18(pretrained=pretrained_backbone)
    bb = IntermediateLayerGetter(bb, return_layers={
        "layer4": "out", "layer1": "skip1", "layer2": "skip2", "layer3": "aux"})
    decoder = EWaSRDecoder(num_classes=num_classes, ch=512, imu=False, mixer=mixer,
                           enricher=enricher, ch_sim=256, project=False)
    tcm = TemporalContextModule(512, hist_len=hist_len, mode=mode)
    model = EWaSRT(bb, decoder, tcm, **kwargs)
    if ewasr_weights is not None:  # initialise from released eWaSR (no-IMU) weights
        sd = torch.load(ewasr_weights, map_location="cpu")
        sd = sd.get("model", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("missing (expected: tcm.*):", [k for k in missing if not k.startswith("tcm.")] or "none besides tcm")
        print("unexpected:", unexpected)
    return model


class WaSRTDecoderSmall(nn.Module):
    """WaSR-T decoder (ARM + FFM + ASPP) with ResNet-18 channel sizes.

    Same wiring as WaSR-T's WaSRTDecoder: arm1 on the deepest feature, arm2 (+1x1 conv) on skip2,
    sum, FFM with skip1, ASPP head. WaSR-T (ResNet-101): 2048 / 512 / 256 channels, FFM out 1024.
    Here (ResNet-18): 512 / 128 / 64 channels, FFM out `ffm_ch` (default 256).
    One structural change: WaSR's ResNet-101 is dilated, so its deepest feature has the same
    resolution as skip2. ResNet-18 here is not dilated (stride 32 vs 8), so the deepest
    feature is bilinearly upsampled to skip2's size before the sum.
    """
    def __init__(self, num_classes=3, ch_out=512, ch_skip2=128, ch_skip1=64, ffm_ch=256):
        super().__init__()
        self.arm1 = AttentionRefinementModule(ch_out)
        self.arm2 = nn.Sequential(
            AttentionRefinementModule(ch_skip2, last_arm=True),
            nn.Conv2d(ch_skip2, ch_out, 1))          # equalise channels with arm1
        self.ffm = FeatureFusionModule(ch_skip1, ch_out, ffm_ch)
        self.aspp = ASPPv2(ffm_ch, [6, 12, 18, 24], num_classes)

    def forward(self, x, aux, skip2, skip1, imu_mask=None):
        arm1 = self.arm1(x)
        arm2 = self.arm2(skip2)
        arm1 = F.interpolate(arm1, size=arm2.shape[-2:], mode="bilinear", align_corners=False)
        return self.aspp(self.ffm(skip1, arm1 + arm2))


def wasrt_r18(num_classes=3, hist_len=5, mode="concat", pretrained_backbone=True,
              init_weights=None, ffm_ch=256, **kwargs):
    """ResNet-18 encoder + TCM + WaSR-T-style decoder. `init_weights`: optional eWaSR weights;
    only the backbone.* keys are used (the decoder is a different architecture)."""
    bb = resnet18(pretrained=pretrained_backbone)
    bb = IntermediateLayerGetter(bb, return_layers={
        "layer4": "out", "layer1": "skip1", "layer2": "skip2", "layer3": "aux"})
    model = EWaSRT(bb, WaSRTDecoderSmall(num_classes, ffm_ch=ffm_ch),
                   TemporalContextModule(512, hist_len=hist_len, mode=mode), **kwargs)
    if init_weights is not None:
        sd = torch.load(init_weights, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        sd = {k: v for k, v in sd.items() if k.startswith("backbone.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"loaded {len(sd)} backbone tensors; unexpected: {unexpected}")
    return model


def build_model(arch, hist_len=5, mode="residual", **kw):
    """arch: 'ewasr_t' (eWaSR decoder + TCM) or 'wasrt_r18' (WaSR-T-style decoder + TCM)."""
    if arch == "ewasr_t":
        return ewasr_t_resnet18(hist_len=hist_len, mode=mode, **kw)
    if arch == "wasrt_r18":
        return wasrt_r18(hist_len=hist_len, mode=mode, **kw)
    raise ValueError(f"unknown arch {arch}")