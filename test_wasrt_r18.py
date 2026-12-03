"""Shape / size / speed check for both temporal architectures. Run from the repo root:
  python test_wasrt_r18.py"""
import time, torch
from wasr.temporal import build_model

dev = "cuda" if torch.cuda.is_available() else "cpu"
T, H, W = 5, 384, 512
for arch in ("ewasr_t", "wasrt_r18"):
    m = build_model(arch, hist_len=T, mode="concat", pretrained_backbone=False).to(dev)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    nd = sum(p.numel() for p in m.decoder.parameters()) / 1e6

    # 1. training step: unrolled mode, batch 2, loss.backward() must reach every parameter
    m.train().unrolled()
    out = m({"image": torch.randn(2, 3, H, W, device=dev), "hist_images": torch.randn(2, T, 3, H, W, device=dev)})["out"]
    out.mean().backward()
    no_grad = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None and not k.startswith("backbone")]
    print(f"[{arch}] params {n:.1f}M (decoder {nd:.1f}M) | train out {tuple(out.shape)} | params without grad: {len(no_grad)} {no_grad[:3]}")

    # 2. sequential inference speed
    m.eval().sequential().clear_state()
    x = {"image": torch.randn(1, 3, H, W, device=dev)}
    with torch.no_grad():
        for _ in range(3): m(x)
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(20): m(x)
        if dev == "cuda": torch.cuda.synchronize()
    print(f"[{arch}] sequential inference on {dev}: {(time.time()-t)/20*1000:.1f} ms/frame")
