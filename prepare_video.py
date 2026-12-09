"""Extract PNGs without resizing; optionally resample variable timestamps to constant FPS."""
import argparse
import hashlib
import json
import math
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff


def extract(video: Path, destination: Path, limit: int | None, *, cfr_fps: int | None = None) -> None:
    if destination.exists():
        raise FileExistsError(f"Choose a new frames directory: {destination}")
    if limit is not None and limit < 2:
        raise ValueError("--max-frames must be at least 2")
    if cfr_fps is not None and cfr_fps < 1:
        raise ValueError("--cfr-fps must be positive")
    with closing(ff.read_frames(str(video))) as reader:
        meta = next(reader)
    if not math.isfinite(meta["fps"]) or meta["fps"] <= 0:
        raise ValueError(f"No valid playback frame rate in {video}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "frames"
        staged.mkdir()
        cmd = [ff.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-i", str(video),
               "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24"]
        if cfr_fps is not None:
            cmd += ["-vf", f"fps={cfr_fps}"]
        if limit is not None:
            cmd += ["-frames:v", str(limit)]
        subprocess.run(cmd + [str(staged / "%06d.png")], check=True)
        count = len(list(staged.glob("*.png")))
        if count < 2:
            raise ValueError(f"Only {count} frame(s) decoded from {video}")
        with video.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        info = {"source": video.name, "sha256": digest, "fps": cfr_fps or meta["fps"], "frames": count,
                "size": meta["size"], "start_frame": 0}
        if cfr_fps is not None:
            info["source_fps"] = meta["fps"]
        (staged / "video.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(f"{destination}: {count} frames, {info['fps']} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--cfr-fps", type=int, help="Resample timestamps to constant playback FPS")
    args = parser.parse_args()
    extract(args.video, args.destination, args.max_frames, cfr_fps=args.cfr_fps)
