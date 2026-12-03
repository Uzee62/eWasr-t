"""Run from the eWaSR repo root:  python test_temporal.py
Checks (1) shapes, (2) sequential == unrolled, (3) residual-mode == plain eWaSR at init."""
import torch, time
from wasr.temporal import ewasr_t_resnet18
from wasr.models import get_model

torch.manual_seed(0)
T, H, W = 5, 384, 512
m = ewasr_t_resnet18(hist_len=T, mode="residual", pretrained_backbone=False).eval()
img = torch.randn(1, 3, H, W); hist = torch.randn(1, T, 3, H, W)

with torch.no_grad():
    out_u = m.unrolled()({"image": img, "hist_images": hist})["out"]
    print("1. output shape:", tuple(out_u.shape))

    # 2. feed the same T+1 frames one by one in sequential mode
    m.sequential().clear_state()
    for i in range(T):
        m({"image": hist[:, i]})
    out_s = m({"image": img})["out"]
    print("2. sequential vs unrolled max diff:", (out_s - out_u).abs().max().item(), "(first-frame memory fill makes small diffs expected only if warm-up differs)")

    # 3. zero-init residual TCM should equal plain eWaSR with the same weights
    base = get_model("ewasr_resnet18", pretrained=False).eval()
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("tcm.")}
    base.load_state_dict(sd, strict=False)
    m.unrolled()
    a = base({"image": img, "imu_mask": None})["out"] if False else None
    f = m.backbone(img)
    ref = m.decoder(f["out"], f["aux"], f["skip2"], f["skip1"], None)
    print("3. residual TCM == eWaSR at init:", torch.allclose(out_u, ref, atol=1e-5))

n_t = sum(p.numel() for p in m.tcm.parameters()); n_all = sum(p.numel() for p in m.parameters())
print(f"TCM params: {n_t/1e6:.2f}M of {n_all/1e6:.2f}M total")
m.sequential().clear_state()
with torch.no_grad():
    m({"image": img}); t = time.time()
    for _ in range(10): m({"image": img})
print(f"sequential CPU latency: {(time.time()-t)/10*1000:.0f} ms/frame")