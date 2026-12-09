"""Reproduce the one-pixel FlowMag benchmark locally: python test_1px.py."""
import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from scipy.ndimage import gaussian_filter, shift
from scipy.signal import correlate

from demo import ROOT, MotionMagModel, load_model, load_weights, predict_frame, to_tensor

OUT = ROOT / "outputs" / "test_1px"
OBJECT = (156, 80)
BACKGROUND = (45, 80)


def make_sequence(dx: np.ndarray) -> list[Image.Image]:
    rng = np.random.default_rng(42)

    def texture(height: int, width: int, tint: tuple[int, int, int]) -> np.ndarray:
        noise = gaussian_filter(rng.normal(size=(height, width)), 1.4)
        return (np.array(tint) + 32 * noise[:, :, None] / noise.std()).clip(0, 255)

    background = texture(160, 256, (89, 113, 127))
    # Shift premultiplied RGB and opacity together for subpixel object edges.
    layer = np.zeros((160, 256, 4))
    layer[40:120, 110:204, :3] = texture(80, 94, (176, 142, 89))
    layer[40:120, 110:204, 3] = 1
    frames = []
    for offset in dx:
        moved = shift(layer, (0, offset, 0), order=1, prefilter=False)
        rgb = moved[:, :, :3] + (1 - moved[:, :, 3:]) * background
        frames.append(Image.fromarray(rgb.round().astype(np.uint8)))
    return frames


def locate(ref: np.ndarray, frame: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    """Zero-mean normalized correlation, then subpixel refinement of the 2-D peak."""
    x, y = center
    half, radius = 16, 16
    window = half + radius
    patch = ref[y-half:y+half, x-half:x+half]
    patch = patch - patch.mean()
    search = frame[y-window:y+window, x-window:x+window]
    ones = np.ones_like(patch)
    sums = correlate(search, ones, mode="valid", method="fft")
    squares = correlate(search**2, ones, mode="valid", method="fft")
    variance = np.maximum(0, squares - sums**2 / patch.size)
    norm = np.sqrt(variance * np.sum(patch**2))
    if norm.min() == 0:
        raise ValueError(f"No usable texture for correlation at {center}")
    scores = correlate(search, patch, mode="valid", method="fft") / norm
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    if i in (0, 2 * radius) or j in (0, 2 * radius):
        raise ValueError(f"Peak reached search boundary at {center}")

    def peak(a: float, b: float, c: float) -> float:
        if 2*b <= a+c:
            raise ValueError(f"Ambiguous correlation peak at {center}")
        return 0.5 * (c-a) / (2*b-a-c)

    return np.array([j-radius + peak(*scores[i, j-1:j+2]),
                     i-radius + peak(*scores[i-1:i+2, j])])


def measure(frames: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(frames[0].convert("L"), dtype=float)
    traces = []
    for image in frames:
        gray = np.asarray(image.convert("L"), dtype=float)
        traces.append([locate(ref, gray, center) for center in (OBJECT, BACKGROUND)])
    tracks = np.asarray(traces)
    tracks -= tracks[0].copy()
    return tracks[:, 0, 0], np.linalg.norm(tracks[:, 1], axis=1)


def save_frames(target: Path, frames: list[Image.Image]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        frame.save(target / f"{index:04}.png")


def benchmark(model: MotionMagModel, device: torch.device, output: Path) -> None:
    truth = np.sin(2 * np.pi * np.arange(32) / 32)
    original = make_sequence(truth)
    measured, drift = measure(original)
    amplitude = np.ptp(measured) / 2
    if not (0.9 <= amplitude <= 1.1 and drift.max() < 0.1
            and np.abs(measured - truth).max() < 0.1):
        raise RuntimeError(f"Input calibration failed: amplitude={amplitude}, max drift={drift.max()}, "
                           f"max trajectory error={np.abs(measured - truth).max()}")
    print(f"Calibration: A={amplitude:.4f} px, background={drift.max():.4f} px, "
          f"max trajectory error={np.abs(measured - truth).max():.4f} px")
    save_frames(output / "input", original)
    columns = {"frame": np.arange(32), "truth_dx_px": truth, "input_dx_px": measured,
               "input_bg_drift_px": drift}
    summary = []
    ref = to_tensor(original[0], device)
    for alpha in (1, 4, 8):
        predicted = [original[0]] + [predict_frame(model, ref, im, alpha) for im in original[1:]]
        save_frames(output / f"x{alpha}", predicted)
        obj, bg = measure(predicted)
        amp = np.ptp(obj) / 2
        summary.append((alpha, alpha, amp, abs(amp-alpha), bg.max()))
        columns[f"x{alpha}_dx_px"] = obj
        columns[f"x{alpha}_bg_drift_px"] = bg
        print(f"{alpha}x: A={amp:.4f} px, error={abs(amp-alpha):.4f} px, background={bg.max():.4f} px")

    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("alpha", "target_amp_px", "measured_amp_px", "abs_amp_error_px", "max_bg_drift_px"))
        writer.writerows(summary)
    with (output / "trajectories.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))

    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.plot(4 * truth, "--", label="Tinta: 4 x deplasarea originala")
    ax.plot(columns["x4_dx_px"], ".-", label="FlowMag: deplasarea masurata")
    ax.set(xlabel="Cadru", ylabel="Deplasare orizontala [px]", title="Testul de 1 pixel: FlowMag la 4x")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output / "trajectory_x4.png", dpi=160)


if __name__ == "__main__":
    device = torch.device("cuda")
    benchmark(load_model(load_weights(ROOT / "weights" / "raft_chkpt_00140.pth"), device), device, OUT)
