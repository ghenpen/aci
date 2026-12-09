"""Fit the generator on two public clips and select an adapted checkpoint on a third."""
import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image

from demo import ROOT, MotionMagModel, load_model, load_weights, to_tensor
from train_step import RAFT, load_flow, losses

TRAIN = ("guitar", "camera")
VALIDATION = "subway"
CROP = 192
SEED = 42
STEPS = 48
INTERVAL = 12
LR = 1e-5
COLOR_WEIGHT = 10
ALPHAS = (1, 2, 4, 8)
Pair = tuple[int, int, int, int]


def clip_info(folder: Path, crop: int = CROP) -> dict:
    meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    files = sorted(folder.glob("*.png"))
    if len(files) != meta["frames"] or len(files) < 9 or min(meta["size"]) < crop:
        raise ValueError(f"{folder}: inconsistent frame count, fewer than 9 frames, or smaller than {crop}px")
    if any(p.name != f"{i:06}.png" for i, p in enumerate(files, 1)):
        raise ValueError(f"{folder}: frame numbering is not contiguous")
    return meta


def sample(meta: dict, rng: random.Random, crop: int = CROP, max_gap: int = 8) -> tuple[int, int, int, int]:
    gap = rng.randint(1, max_gap)
    first = rng.randint(1, meta["frames"] - gap)
    width, height = meta["size"]
    return first, first + gap, rng.randint(0, width - crop), rng.randint(0, height - crop)


def evaluate_pair(generator: MotionMagModel, flow: RAFT, device: torch.device, folder: Path,
                  pair: Pair, alpha: int, crop: int) -> tuple[torch.Tensor, torch.Tensor]:
    first, second, x, y = pair
    tensors = []
    for i in (first, second):
        with Image.open(folder / f"{i:06}.png") as im:
            patch = im.convert("RGB").crop((x, y, x + crop, y + crop))
            tensors.append(to_tensor(patch, device).unsqueeze(0))
    return losses(generator, flow, tensors[0], tensors[1], alpha)


@torch.no_grad()
def score(generator: MotionMagModel, flow: RAFT, device: torch.device, frames: Path,
          pairs: dict[str, list[Pair]], crop: int) -> dict:
    per_clip = {}
    for name, locations in pairs.items():
        values = [evaluate_pair(generator, flow, device, frames / name, pair, alpha, crop)
                  for pair in locations for alpha in ALPHAS]
        mag, rgb = (sum(t.item() for t in group) / len(values) for group in zip(*values))
        per_clip[name] = {"motion": mag, "color": rgb, "total": mag + COLOR_WEIGHT * rgb}
        if not math.isfinite(per_clip[name]["total"]):
            raise RuntimeError(f"Nonfinite evaluation loss on {name}")
    return {**{k: sum(row[k] for row in per_clip.values()) / len(per_clip)
               for k in ("motion", "color", "total")}, "per_clip": per_clip}


def run(output: Path, *, frames: Path = ROOT / "data" / "frames", train: Sequence[str] = TRAIN,
        validation: Sequence[str] = (VALIDATION,), steps: int = STEPS, interval: int = INTERVAL,
        crop: int = CROP, max_gap: int = 8) -> None:
    device = torch.device("cuda")
    clips = {name: clip_info(frames / name, crop) for name in (*train, *validation)}
    if len({clip["sha256"] for clip in clips.values()}) != len(train) + len(validation):
        raise ValueError("Duplicate source video in the development split")
    rng = random.Random(SEED)
    val_rng = random.Random(SEED + 1)
    val_pairs = {name: [sample(clips[name], val_rng, crop, max_gap) for _ in range(4)]
                 for name in validation}
    torch.manual_seed(SEED)
    official = ROOT / "weights" / "raft_chkpt_00140.pth"
    state = load_weights(official)
    generator = load_model(state, device)
    flow, frozen_state = load_flow(state, device)
    # Keep BatchNorm statistics fixed for batch size one; eval() does not disable gradients.
    optimizer = torch.optim.Adam(generator.parameters(), lr=LR)

    def validate(step: int) -> dict:
        result = score(generator, flow, device, frames, val_pairs, crop)
        print(f"validation step {step:02}: {result['total']:.6f}", flush=True)
        return {"step": step, **result}

    output.mkdir(parents=True, exist_ok=False)
    validations = [validate(0)]
    history = []
    best = None
    for step in range(1, steps + 1):
        name = train[(step - 1) % len(train)]
        pair = sample(clips[name], rng, crop, max_gap)
        alpha = rng.choice(ALPHAS)
        optimizer.zero_grad(set_to_none=True)
        motion, color = evaluate_pair(generator, flow, device, frames / name, pair, alpha, crop)
        total = motion + COLOR_WEIGHT * color
        if not torch.isfinite(total).item():
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"step": step, "clip": name, "pair_xy": pair, "alpha": alpha,
                        "motion": motion.item(), "color": color.item(), "total": total.item()})
        if step % interval == 0 or step == steps:
            result = validate(step)
            validations.append(result)
            if best is None or result["total"] < best["total"]:
                best = result
                weights = {"module." + k: v.cpu() for k, v in generator.state_dict().items()}
                torch.save({"state_dict": weights, "step": step}, output / "adapted.pth")

    if not all(torch.equal(t.cpu(), frozen_state[k]) for k, t in flow.state_dict().items()):
        raise RuntimeError("Frozen RAFT state changed")
    report = {
        "official_checkpoint": official.name, "train_clips": train, "validation_clips": validation,
        "clips": clips, "seed": SEED, "crop_px": crop, "lr": LR, "steps": steps, "max_gap": max_gap,
        "batch_size": 1, "optimizer": "Adam", "color_weight": COLOR_WEIGHT,
        "alphas": ALPHAS, "gradient_norm_limit": 1.0, "raft_iterations": 5,
        "validation_pairs_xy": val_pairs, "validation": validations, "best_adapted": best,
        "training": history, "raft_unchanged": True, "torch": str(torch.__version__),
    }
    if len(validation) == 1:
        report["validation_clip"] = validation[0]
        report["validation_pairs_xy"] = val_pairs[validation[0]]
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}; best adapted: {best}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "mit_finetune",
                        help="New directory for the checkpoint and experiment log")
    run(parser.parse_args().out)
