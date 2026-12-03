"""Run eWaSR-T inference on a video or an ordered folder of frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from datasets.transforms import PytorchHubNormalization
from wasr.temporal import ewasr_t_resnet18

COLORS = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)
OBSTACLE_CLASS = 0


def get_arguments():
    p = argparse.ArgumentParser(
        description="Run temporal eWaSR-T inference on a video or image folder."
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Input video path.")
    source.add_argument("--image_dir", type=Path, help="Folder of ordered JPG frames.")
    p.add_argument("--weights", required=True, help="eWaSR or eWaSR-T checkpoint.")
    p.add_argument("--output", type=Path, help="Output video path (with --video).")
    p.add_argument("--output_dir", type=Path, help="Output frame folder (with --image_dir).")
    p.add_argument("--mode", default="residual", choices=["residual", "concat"])
    p.add_argument("--hist_len", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="Resize frames to this size for inference; output retains original dimensions.",
    )
    p.add_argument(
        "--show-blobs",
        action="store_true",
        help="Outline connected obstacle regions in the output.",
    )
    args = p.parse_args()

    if args.hist_len < 1:
        p.error("--hist_len must be greater than zero.")
    if args.max_frames is not None and args.max_frames < 1:
        p.error("--max_frames must be greater than zero.")
    if args.size is not None and any(size < 1 for size in args.size):
        p.error("--size dimensions must be greater than zero.")
    if args.video is not None:
        if args.output is None or args.output_dir is not None:
            p.error("Use --output with --video, and do not provide --output_dir.")
    elif args.output_dir is None or args.output is not None:
        p.error("Use --output_dir with --image_dir, and do not provide --output.")

    return args


def load_model(args):
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise FileNotFoundError("Weights checkpoint does not exist: %s" % weights_path)

    model = ewasr_t_resnet18(
        hist_len=args.hist_len, mode=args.mode, pretrained_backbone=False
    )
    state_dict = torch.load(str(weights_path), map_location="cpu")
    state_dict = state_dict.get("model", state_dict)
    has_tcm = any(key.startswith("tcm.") for key in state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    incompatible = bool(unexpected) or (
        any(not key.startswith("tcm.") for key in missing)
        or (has_tcm and missing)
    )
    if incompatible:
        raise RuntimeError(
            "Checkpoint is incompatible with eWaSR-T ResNet-18 "
            "(missing: %s; unexpected: %s)." % (missing, unexpected)
        )
    print(
        "Loaded weights (%s)"
        % ("eWaSR-T checkpoint" if has_tcm else "plain eWaSR, TCM left at init")
    )
    print(
        "missing:",
        missing if len(missing) < 10 else "%d keys" % len(missing),
        "| unexpected:",
        unexpected if len(unexpected) < 10 else "%d keys" % len(unexpected),
    )
    if args.mode == "concat" and not has_tcm:
        print(
            "WARNING: concat-mode TCM is untrained here; expect poor masks. "
            "Use --mode residual or fine-tune."
        )

    return model.sequential().eval().to(args.device)


def predict_frame(model, frame_rgb, normalize, device, size):
    image = frame_rgb
    if size is not None:
        image = cv2.resize(frame_rgb, tuple(size), interpolation=cv2.INTER_LINEAR)
    tensor = normalize(image).unsqueeze(0).float().to(device)
    logits = model({"image": tensor})["out"]
    logits = F.interpolate(
        logits, size=frame_rgb.shape[:2], mode="bilinear", align_corners=False
    )
    return logits.argmax(1)[0].cpu().numpy()


def create_overlay(frame_rgb, classes, show_blobs):
    overlay = (frame_rgb * 0.7 + COLORS[classes] * 0.3).astype(np.uint8)
    if show_blobs:
        obstacle_mask = (classes == OBSTACLE_CLASS).astype(np.uint8)
        contours, _ = cv2.findContours(
            obstacle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 0, 255), 2)
    return overlay


def predict_video(args, model, normalize):
    if not args.video.is_file():
        raise FileNotFoundError("Input video does not exist: %s" % args.video)
    if args.video.resolve() == args.output.resolve():
        raise ValueError("The output path must differ from the input video path.")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open input video: %s" % args.video)

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Input video has invalid frame rate or dimensions.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError("Could not create output video: %s" % args.output)

    total = frame_count if frame_count > 0 else None
    if args.max_frames is not None:
        total = min(total, args.max_frames) if total is not None else args.max_frames
    processed = 0
    try:
        with torch.no_grad(), tqdm(total=total, unit="frame") as progress:
            while args.max_frames is None or processed < args.max_frames:
                ok, frame_bgr = capture.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                classes = predict_frame(
                    model, frame_rgb, normalize, args.device, args.size
                )
                overlay_rgb = create_overlay(frame_rgb, classes, args.show_blobs)
                writer.write(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                processed += 1
                progress.update(1)
    finally:
        capture.release()
        writer.release()

    if processed == 0:
        raise RuntimeError("No frames were read from the input video.")
    print("Processed %d frames. Output: %s" % (processed, args.output))


def predict_image_dir(args, model, normalize):
    if not args.image_dir.is_dir():
        raise NotADirectoryError("Image folder does not exist: %s" % args.image_dir)
    frames = sorted(args.image_dir.glob("*.jpg"))
    if args.max_frames is not None:
        frames = frames[:args.max_frames]
    if not frames:
        raise RuntimeError("No JPG frames found in: %s" % args.image_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for frame_path in tqdm(frames, unit="frame"):
            frame_rgb = np.array(Image.open(frame_path).convert("RGB"))
            classes = predict_frame(
                model, frame_rgb, normalize, args.device, args.size
            )
            overlay = create_overlay(frame_rgb, classes, args.show_blobs)
            Image.fromarray(overlay).save(args.output_dir / (frame_path.stem + "m.png"))


def main():
    args = get_arguments()
    model = load_model(args)
    normalize = PytorchHubNormalization()

    if args.video is not None:
        predict_video(args, model, normalize)
    else:
        predict_image_dir(args, model, normalize)


if __name__ == "__main__":
    main()
