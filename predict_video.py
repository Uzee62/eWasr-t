# """Run eWaSR-T (ResNet-18 + Temporal Context Module) on an ordered folder of frames.
# Place in the eWaSR repo root. Frames are processed in sorted order, one at a time
# (sequential mode), so the TCM carries memory from frame to frame.

# Example:
#   python predict_video.py --image_dir my_data/images --weights pretrained/ewasr_resnet18.pth \
#       --output_dir output/ewasr_t --mode residual --hist_len 5
# """
# import argparse
# from pathlib import Path
# import numpy as np
# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm.auto import tqdm

# from datasets.transforms import PytorchHubNormalization
# from wasr.temporal import ewasr_t_resnet18

# COLORS = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)  # same as predict.py


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("--image_dir", required=True)
#     p.add_argument("--weights", required=True,
#                    help="Either plain eWaSR weights (no TCM keys) or a fine-tuned eWaSR-T checkpoint.")
#     p.add_argument("--output_dir", required=True)
#     p.add_argument("--mode", default="residual", choices=["residual", "concat"])
#     p.add_argument("--hist_len", type=int, default=5)
#     p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
#     p.add_argument("--max_frames", type=int, default=None)
#     args = p.parse_args()

#     model = ewasr_t_resnet18(hist_len=args.hist_len, mode=args.mode, pretrained_backbone=False)
#     sd = torch.load(args.weights, map_location="cpu")
#     sd = sd.get("model", sd)
#     has_tcm = any(k.startswith("tcm.") for k in sd)
#     missing, unexpected = model.load_state_dict(sd, strict=False)
#     print(f"Loaded weights ({'eWaSR-T checkpoint' if has_tcm else 'plain eWaSR, TCM left at init'})")
#     print("missing:", missing if len(missing) < 10 else f"{len(missing)} keys", "| unexpected:", unexpected)
#     if not has_tcm and args.mode == "concat":
#         print("WARNING: concat-mode TCM is untrained here; expect poor masks. Use --mode residual or fine-tune.")

#     model = model.sequential().eval().to(args.device)
#     model.clear_state()
#     norm = PytorchHubNormalization()

#     frames = sorted(Path(args.image_dir).glob("*.jpg"))[: args.max_frames]
#     out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

#     with torch.no_grad():
#         for fp in tqdm(frames):
#             img = np.array(Image.open(fp).convert("RGB"))
#             x = norm(img).unsqueeze(0).float().to(args.device)
#             logits = model({"image": x})["out"]
#             logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
#             cls = logits.argmax(1)[0].cpu().numpy()
#             overlay = (img * 0.7 + COLORS[cls] * 0.3).astype(np.uint8)  # same blend as predict.py
#             Image.fromarray(overlay).save(out_dir / f"{fp.stem}m.png")


# if __name__ == "__main__":
#     main()


"""Run eWaSR-T (ResNet-18 + Temporal Context Module) on an ordered folder of frames.
Place in the eWaSR repo root. Frames are processed in sorted order, one at a time
(sequential mode), so the TCM carries memory from frame to frame.

Example:
  python predict_video.py --image_dir my_data/images --weights pretrained/ewasr_resnet18.pth \
      --output_dir output/ewasr_t --mode residual --hist_len 5
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from datasets.transforms import PytorchHubNormalization
from wasr.temporal import build_model

COLORS = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)  # same as predict.py


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--weights", required=True,
                   help="Either plain eWaSR weights (no TCM keys) or a fine-tuned eWaSR-T checkpoint.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--arch", default="ewasr_t", choices=["ewasr_t", "wasrt_r18"])
    p.add_argument("--mode", default="residual", choices=["residual", "concat"])
    p.add_argument("--hist_len", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_frames", type=int, default=None)
    args = p.parse_args()

    model = build_model(args.arch, hist_len=args.hist_len, mode=args.mode, pretrained_backbone=False)
    sd = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    has_tcm = any(k.startswith("tcm.") for k in sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded weights ({'eWaSR-T checkpoint' if has_tcm else 'plain eWaSR, TCM left at init'})")
    print("missing:", missing if len(missing) < 10 else f"{len(missing)} keys", "| unexpected:", unexpected)
    if not has_tcm and args.mode == "concat":
        print("WARNING: concat-mode TCM is untrained here; expect poor masks. Use --mode residual or fine-tune.")

    model = model.sequential().eval().to(args.device)
    model.clear_state()
    norm = PytorchHubNormalization()

    frames = sorted(Path(args.image_dir).glob("*.jpg"))[: args.max_frames]
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for fp in tqdm(frames):
            img = np.array(Image.open(fp).convert("RGB"))
            x = norm(img).unsqueeze(0).float().to(args.device)
            logits = model({"image": x})["out"]
            logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
            cls = logits.argmax(1)[0].cpu().numpy()
            overlay = (img * 0.7 + COLORS[cls] * 0.3).astype(np.uint8)  # same blend as predict.py
            Image.fromarray(overlay).save(out_dir / f"{fp.stem}m.png")


if __name__ == "__main__":
    main()