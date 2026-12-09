"""Compare the two frozen checkpoints; read only the pre-extracted final-test inputs."""
import csv
import hashlib
import json
from pathlib import Path

import torch

from demo import ROOT, load_model, load_weights, render
from test_1px import benchmark


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    device = torch.device("cuda")
    output = ROOT / "outputs" / "test_final"
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = {
        "oficial": ROOT / "weights" / "raft_chkpt_00140.pth",
        "ajustat": ROOT / "outputs" / "mit_finetune" / "adapted.pth",
    }
    models = {name: load_model(load_weights(path), device) for name, path in checkpoints.items()}
    metrics = []
    for name, model in models.items():
        folder = output / "sintetic" / name
        benchmark(model, device, folder)
        with (folder / "summary.csv").open(newline="", encoding="utf-8") as file:
            metrics.extend({"model": name, **row} for row in csv.DictReader(file))
    with (output / "comparatie_1px.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    clips = {}
    for clip in ("deget", "frunza"):
        folder = ROOT / "data" / "frames" / "test_final" / clip
        meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
        frames = sorted(folder.glob("*.png"))
        if len(frames) != meta["frames"] or len(frames) < 2:
            raise ValueError(f"{folder}: unexpected frame count")
        for alpha in (1, 4, 8):
            render(frames, models["oficial"], device, alpha, meta["fps"], output / f"{clip}_x{alpha}.mp4",
                   adapted=models["ajustat"])
        clips[clip] = meta

    manifest = {"clips": clips, "checkpoint_sha256": {k: sha256(p) for k, p in checkpoints.items()},
                "panels": ["original", "oficial", "ajustat"], "alphas": [1, 4, 8]}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
