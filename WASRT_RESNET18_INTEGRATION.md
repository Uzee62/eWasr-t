# WaSR-T-style decoder with ResNet-18 and temporal context

## What this model is

This repository now has two temporal model variants:

- `ewasr_t`: ResNet-18 + temporal context module (TCM) + the existing eWaSR decoder.
- `wasrt_r18`: ResNet-18 + TCM + a WaSR-T-style decoder adapted to ResNet-18.

The WaSR-T-style decoder is not a global replacement of `EWaSRDecoder`. It is a
separate implementation, `WaSRTDecoderSmall`, in
[`wasr/temporal.py`](./wasr/temporal.py). The `wasrt_r18()` factory pairs it with
a ResNet-18 backbone and the TCM. In [`train_t.py`](./train_t.py), select this
model with `--arch wasrt_r18`; the default `ewasr_t` still uses the eWaSR
decoder.

## How the ResNet-18 decoder is wired

The ResNet-18 feature extractor exposes these outputs:

| Feature | ResNet-18 stage | Channels | Approx. output stride |
|---|---|---:|---:|
| `skip1` | `layer1` | 64 | 4 |
| `skip2` | `layer2` | 128 | 8 |
| `aux` | `layer3` | 256 | 16 |
| `out` | `layer4` | 512 | 32 |

The decoder follows the ARM, FFM, and ASPP path in
[WaSR-T's `WaSRTDecoder`](https://github.com/lojzezust/WaSR-T/blob/master/wasr_t/wasr_t.py),
with widths changed to match ResNet-18:

1. The TCM-enhanced `out` feature goes through ARM1 (512 channels).
2. `skip2` goes through ARM2 (128 channels), then a 1x1 convolution maps it to
   512 channels.
3. ARM1 is resized to ARM2's spatial size, and the two features are added.
4. The FFM combines that result with `skip1` (64 channels) and outputs 256
   channels.
5. ASPPv2 produces the class logits from four atrous branches with rates
   `[6, 12, 18, 24]`.

The resize before the ARM addition is needed because this ResNet-18 is not
dilated: its deepest feature is lower resolution than `skip2`. The shared FFM,
ARM, and ASPPv2 building blocks are in [`wasr/layers.py`](./wasr/layers.py).

## What the temporal context module does

The TCM operates on the deepest 512-channel `out` feature before the decoder.
With `--hist_len 5`, it combines the current frame with five historical frames.
In `concat` mode, it:

1. Projects each deep feature from 512 to 256 channels.
2. Uses a 3D convolution to aggregate the temporal feature volume.
3. Concatenates the aggregate (256 channels) with the latest projected feature
   (256 channels), returning 512 channels for ARM1.

During sequential inference, the TCM keeps a rolling feature memory and should
be cleared between separate video sequences. During training, the dataset must
provide the ordered history frames expected by the temporal dataset loader.
`--backbone_grad_steps` includes the current frame in its count: with the value
`2`, gradients flow through the current frame and the most recent history frame;
with `1`, only the current frame receives backbone gradients.

`concat` follows the original WaSR-T-style temporal aggregation. `residual` is
an alternative in this repository; it is not the original WaSR-T aggregation.
The training and inference settings must use the same TCM mode and history
length.

## Training command

For example:

```bash
python train_t.py \
  --train_config configs/colab_train_t.yaml \
  --val_config configs/colab_val_t.yaml \
  --arch wasrt_r18 \
  --tcm_mode concat \
  --model_name abl_wasrt \
  --output_dir "$OUT" \
  --batch_size 4 \
  --epochs 50 \
  --workers 2 \
  --hist_len 5 \
  --backbone_grad_steps 2 \
  --init_weights pretrained/ewasr_resnet18.pth
```

For `wasrt_r18`, `--init_weights` loads the matching ResNet backbone tensors
from the eWaSR checkpoint. It does **not** load eWaSR decoder weights into the
new decoder: the decoder and TCM are newly initialized and must be trained.
Consequently, a checkpoint trained with `--arch ewasr_t` is not a trained
WaSR-T-style decoder checkpoint.

The Colab startup output from this run showed `arch='wasrt_r18'` and
`loaded 120 backbone tensors; unexpected: []`, which confirms that the
ResNet-18 WaSR-T-style model path and backbone initialization were selected.
That startup output alone does not establish final validation performance.

## How this may help

The TCM lets the model use recent frame context in addition to the current
frame. This can help predictions remain more temporally stable and reduce
frame-to-frame flicker. The decoder combines deep semantic features with
higher-resolution ResNet skips and multi-scale ASPP features, which can help
localize objects at different scales.

These are intended benefits, not guaranteed improvements. Compare validation
metrics and inspect overlays against the eWaSR-decoder baseline. The temporal
module adds computation and memory; the original ResNet-101 WaSR-T decoder was
also wider, so this ResNet-18 adaptation is not identical in capacity or
pretrained weights.

## Inference compatibility

Inference must construct the same architecture (`wasrt_r18`), TCM mode
(`concat` for this run), and history length (`5`) used during training.
Selecting `ewasr_t` instead will construct the eWaSR decoder, not this decoder.
Also check the inference script's input mode: the current
[`predict_video.py`](./predict_video.py) accepts an ordered JPG image directory;
it does not itself accept an MP4 video.
