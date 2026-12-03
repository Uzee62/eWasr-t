"""Did the TCM learn anything? Compares a trained eWaSR-T checkpoint with the plain eWaSR baseline.
Run from the repo root:
  python diagnose.py --trained path/to/weights.pth --baseline pretrained/ewasr_resnet18.pth \
      --image_dir my_data/images --n 150
Reports (1) how far the TCM weights moved from zero, (2) how much the outputs differ,
(3) frame-to-frame flicker of each model (lower = more temporally stable)."""
import argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
from datasets_t.transforms import PytorchHubNormalization
from wasr.temporal import ewasr_t_resnet18


def load_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in sd:   # raw Lightning checkpoint
        sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd["state_dict"].items()}
    elif isinstance(sd.get("model"), dict):
        sd = sd["model"]
    return sd


def build(path, dev, hist_len, mode):
    m = ewasr_t_resnet18(hist_len=hist_len, mode=mode, pretrained_backbone=False)
    missing, unexpected = m.load_state_dict(load_sd(path), strict=False)
    print(f"{Path(path).name}: missing={len(missing)} unexpected={len(unexpected)}",
          "(tcm keys missing -> TCM stays at its zero init)" if any(k.startswith('tcm.') for k in missing) else "")
    return m.sequential().eval().to(dev)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--trained", required=True); a.add_argument("--baseline", required=True)
    a.add_argument("--image_dir", required=True); a.add_argument("--n", type=int, default=150)
    a.add_argument("--hist_len", type=int, default=5); a.add_argument("--mode", default="residual")
    a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, base = build(a.trained, dev, a.hist_len, a.mode), build(a.baseline, dev, a.hist_len, a.mode)

    w = tr.tcm.proj.weight.detach()
    print(f"\n1. TCM projection weights (start at exactly 0): mean|w|={w.abs().mean():.2e}  max|w|={w.abs().max():.2e}")

    norm = PytorchHubNormalization()
    frames = sorted(Path(a.image_dir).glob("*.jpg"))[: a.n]
    tr.clear_state(); base.clear_state()
    d_logit, d_pix, fl_tr, fl_base, prev = [], [], [], [], None
    with torch.no_grad():
        for fp in frames:
            x = norm(np.array(Image.open(fp).convert("RGB"))).unsqueeze(0).float().to(dev)
            lt, lb = tr({"image": x})["out"], base({"image": x})["out"]
            ct, cb = lt.argmax(1), lb.argmax(1)
            d_logit.append((lt - lb).abs().mean().item()); d_pix.append((ct != cb).float().mean().item())
            if prev is not None:
                fl_tr.append((ct != prev[0]).float().mean().item()); fl_base.append((cb != prev[1]).float().mean().item())
            prev = (ct, cb)
    print(f"2. Output difference vs baseline over {len(frames)} frames:")
    print(f"   mean |logit diff| = {np.mean(d_logit):.4f}   pixels with different class = {100*np.mean(d_pix):.3f}%")
    print(f"3. Flicker (pixels changing class between consecutive frames):")
    print(f"   baseline eWaSR = {100*np.mean(fl_base):.3f}%   trained eWaSR-T = {100*np.mean(fl_tr):.3f}%")

if __name__ == "__main__":
    main()