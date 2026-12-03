import torch
from wasr.temporal import ewasr_t_resnet18

torch.manual_seed(0)
T = 5
m = ewasr_t_resnet18(hist_len=T, mode="residual", pretrained_backbone=False).eval()
img = torch.randn(1, 3, 384, 512)
hist = torch.randn(1, T, 3, 384, 512)

def run_unrolled(h):
    m.unrolled()
    return m({"image": img, "hist_images": h})["out"]

def run_sequential(h):
    m.sequential().clear_state()
    for i in range(T):
        m({"image": h[:, i]})
    return m({"image": img})["out"]

with torch.no_grad():
    base = run_unrolled(hist)                       # zero-init TCM = plain eWaSR
    torch.nn.init.normal_(m.tcm.proj.weight, std=0.05)
    u = run_unrolled(hist)
    s = run_sequential(hist)
    u2 = run_unrolled(torch.randn(1, T, 3, 384, 512))  # different history

print("A. TCM changes output (should be > 0):      ", (u - base).abs().max().item())
print("B. sequential vs unrolled (should be ~0):   ", (u - s).abs().max().item())
print("C. output depends on history (should be >0):", (u - u2).abs().max().item())
