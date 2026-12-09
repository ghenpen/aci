"""REDS: matched-budget two-clip vs. hundred-clip fine-tuning and frozen evaluation."""
import argparse
import csv
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from PIL import Image

from demo import ROOT, load_model, load_weights, render
from finetune import clip_info, run, sample, score
from test_1px import benchmark
from train_step import load_flow

FRAMES = ROOT / "data" / "frames" / "reds100"
OFFICIAL = ROOT / "weights" / "raft_chkpt_00140.pth"
CROP, GAP = 160, 2
STEPS, INTERVAL = 300, 100
ARCHIVES = {
    "train": "ff20eac3c20cd401d1380f9c36830f726d9fba6e926f247c99895eb82c7bebfe",
    "val": "f8d89c1f3b5f15d972352b2243f5860c3ec7ca7a1222cf5026ac9f4a50442ada",
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare() -> None:
    if FRAMES.exists():
        raise FileExistsError(f"Dataset directory already exists: {FRAMES}")
    rng = random.Random(42)
    train = rng.sample(range(240), 100)
    reserved = rng.sample(range(30), 10)
    names = {"train": [f"train_{i:03}" for i in train],
             "validation": [f"val_{i:03}" for i in reserved[:4]],
             "holdout": [f"val_{i:03}" for i in reserved[4:]]}
    fingerprints = set()
    FRAMES.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FRAMES.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        for split, ids in (("train", train), ("val", reserved)):
            archive = ROOT / "data" / "raw" / f"{split}_sharp_bicubic.zip"
            with archive.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != ARCHIVES[split]:
                    raise ValueError(f"Archive SHA-256 mismatch: {archive}")
            with ZipFile(archive) as z:
                for i in ids:
                    name = f"{split}_{i:03}"
                    folder = staged / name
                    folder.mkdir()
                    prefix = f"{split}/{split}_sharp_bicubic/X4/{i:03}"
                    digest = hashlib.sha256()
                    for j in range(100):
                        data = z.read(f"{prefix}/{j:08}.png")
                        if j == 0:
                            with Image.open(BytesIO(data)) as im:
                                size = im.size
                            if size != (320, 180):
                                raise ValueError(f"Unexpected REDS dimensions: {name} {size}")
                        digest.update(data)
                        (folder / f"{j+1:06}.png").write_bytes(data)
                    signature = digest.hexdigest()
                    if signature in fingerprints:
                        raise ValueError(f"Duplicate sequence content: {name}")
                    fingerprints.add(signature)
                    write_json(folder / "video.json", {"source": prefix, "sha256": signature,
                               "size": size, "fps": 24, "frames": 100, "start_frame": 0})
        write_json(staged / "split.json", {**names, "archive_sha256": ARCHIVES,
                   "source": "https://seungjunnah.github.io/Datasets/reds.html",
                   "license": "https://creativecommons.org/licenses/by/4.0/"})
        staged.rename(FRAMES)
    print("Prepared 100 training, 4 validation and 6 held-out REDS clips (100 frames each).")


def experiment(output: Path) -> None:
    split = json.loads((FRAMES / "split.json").read_text(encoding="utf-8"))
    train, validation, holdout = (split[k] for k in ("train", "validation", "holdout"))
    if [len(train), len(validation), len(holdout)] != [100, 4, 6] or len(set(train + validation + holdout)) != 110:
        raise ValueError("Invalid REDS split")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "split.json", split)
    for count in (2, 100):
        run(output / f"train{count}", frames=FRAMES, train=train[:count], validation=validation,
            steps=STEPS, interval=INTERVAL, crop=CROP, max_gap=GAP)

    device = torch.device("cuda")
    state = load_weights(OFFICIAL)
    flow, _ = load_flow(state, device)
    models = {"official": load_model(state, device)}
    for n in (2, 100):
        models[f"train{n}"] = load_model(load_weights(output / f"train{n}" / "adapted.pth"), device)
    rng = random.Random(44)
    pairs = {}
    for name in holdout:
        info = clip_info(FRAMES / name, CROP)
        pairs[name] = [sample(info, rng, CROP, GAP) for _ in range(4)]
    results = {name: score(model, flow, device, FRAMES, pairs, CROP) for name, model in models.items()}
    write_json(output / "holdout.json", {"pairs_xy": pairs, "scores": results})
    rows = []
    for name, model in models.items():
        dest = output / "synthetic" / name
        benchmark(model, device, dest)
        with (dest / "summary.csv").open(newline="", encoding="utf-8") as file:
            rows.extend({"model": name, **r} for r in csv.DictReader(file))
    with (output / "synthetic.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    examples = [(holdout[0], FRAMES / holdout[0])]
    # Previously inspected local examples are regression checks, not new holdouts.
    for clip in ("deget", "frunza"):
        folder = ROOT / "data" / "frames" / "test_final" / clip
        if folder.is_dir():
            examples.append((clip, folder))
    for clip, folder in examples:
        meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
        frames = sorted(folder.glob("*.png"))
        if len(frames) != meta["frames"]:
            raise ValueError(f"Incorrect number of prepared frames: {clip}")
        render(frames, models["train2"], device, 4, meta["fps"], output / f"{clip}_x4.mp4",
               adapted=models["train100"], model_labels=("2 clipuri", "100 clipuri"))
    print("Held-out scores:", {k: round(v["total"], 6) for k, v in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "reds100")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        experiment(args.out)
