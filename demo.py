import argparse
import json
import math
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
# FlowMag is a script repository and uses top-level sibling imports.
sys.path.insert(0, str(UPSTREAM))
from model import MotionMagModel


def load_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    return torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"]


def load_model(state: dict[str, torch.Tensor], device: torch.device) -> MotionMagModel:
    config = OmegaConf.load(UPSTREAM / "configs" / "alpha16.color10.yaml")
    config.train.is_training = False
    model = MotionMagModel(config)
    # DataParallel saved the training-only flow estimator alongside the generator.
    model.load_state_dict({
        key.removeprefix("module."): value for key, value in state.items()
        if not key.startswith("module.mm_loss_fn.")
    }, strict=True)
    return model.eval().to(device)


def to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).to(device, torch.float32) / 255


@torch.inference_mode()
def predict_frame(model: MotionMagModel, reference: torch.Tensor,
                  original: Image.Image, alpha: float) -> Image.Image:
    current = to_tensor(original, reference.device)
    pair = torch.stack((reference, current), dim=1).unsqueeze(0)
    pred = model(pair, alpha=alpha)[0, :, 0]
    return Image.fromarray((pred * 255).round().byte().permute(1, 2, 0).cpu().numpy())


@torch.inference_mode()
def render(frames: list[Path], model: MotionMagModel, device: torch.device,
           alpha: float, fps: float, output: Path, *, adapted: MotionMagModel | None = None,
           model_labels: tuple[str, str] = ("Oficial", "Ajustat")) -> None:
    with Image.open(frames[0]) as first:
        width, height = first.size
        reference = to_tensor(first.convert("RGB"), device)

    header = 24
    panel_width = width * (2 if adapted is None else 3)
    size = (panel_width + panel_width % 2, height + header + height % 2)
    canvas = Image.new("RGB", size)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "Original", fill="white")
    label = "FlowMag" if adapted is None else model_labels[0]
    draw.text((width + 8, 4), f"{label} {alpha:g}x", fill="white")
    if adapted is not None:
        draw.text((2 * width + 8, 4), f"{model_labels[1]} {alpha:g}x", fill="white")

    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "comparison.mp4"
        with closing(imageio_ffmpeg.write_frames(
            str(staged), size, fps=fps, codec="libx264", quality=8, macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )) as encoder:
            encoder.send(None)
            for index, path in enumerate(frames):
                with Image.open(path) as source:
                    original = source.convert("RGB")
                if original.size != (width, height):
                    raise ValueError(f"{path}: expected {(width, height)}, got {original.size}")
                if index == 0:
                    result = original
                else:
                    result = predict_frame(model, reference, original, alpha)
                canvas.paste(original, (0, header))
                canvas.paste(result, (width, header))
                if adapted is not None:
                    tuned = original if index == 0 else predict_frame(adapted, reference, original, alpha)
                    canvas.paste(tuned, (2 * width, header))
                encoder.send(canvas.tobytes())
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(staged))
        if count != len(frames):
            raise RuntimeError(f"MP4 verification failed: decoded {count}/{len(frames)} frames")
        staged.replace(output)
    print(f"{output}: {count} frames, {size[0]}x{size[1]}, {fps:g} fps, alpha={alpha:g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare original frames and FlowMag on CUDA.")
    parser.add_argument("--frames", type=Path, default=UPSTREAM / "data" / "example",
                        help="Directory of zero-padded PNG frames in playback order")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "raft_chkpt_00140.pth")
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--fps", type=float, help="Override the source playback FPS")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.alpha <= 16:
        parser.error("--alpha must be in the model's training range [1, 16]")
    meta = args.frames / "video.json"
    fps = args.fps
    if fps is None:
        fps = json.loads(meta.read_text(encoding="utf-8"))["fps"] if meta.exists() else 30.0
    if not math.isfinite(fps) or fps <= 0:
        parser.error("--fps must be finite and positive")
    frames = sorted(args.frames.glob("*.png"))
    if len(frames) < 2:
        parser.error(f"at least two PNG frames are required in {args.frames}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; check the NVIDIA driver and CUDA PyTorch installation")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)} (PyTorch {torch.__version__})")
    model = load_model(load_weights(args.checkpoint), device)
    output = args.output or ROOT / "outputs" / f"{args.frames.name}_x{args.alpha:g}.mp4"
    render(frames, model, device, args.alpha, fps, output)


if __name__ == "__main__":
    main()
