"""Camera frames of a LeRobot dataset as JPEGs in shared memory, for fast random access during training.

LeRobot decodes the videos frame by frame in worker processes for every sample, which limits image training to 2-3
steps per second. This module decodes every video once, in order, and stores the frames as JPEGs (quality 92) in
/dev/shm; a batch then costs about 2 ms of CPU time per image. The folder is shared by all trainings on the same
dataset; delete it afterwards (python scripts/cp/frame_cache.py --remove DATASET_ROOT).

Usage: uv run --no-sync python scripts/cp/frame_cache.py DATASET_ROOT [--workers 16] [--quality 92] [--remove]
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

CACHE_ROOT = Path(os.environ.get("FRAME_CACHE", "/dev/shm/cp_frames"))


def cache_dir(root: Path) -> Path:
    """One folder per dataset content: the name plus a hash of its size and episode table."""
    info = (root / "meta" / "info.json").read_bytes()
    stamp = sorted((str(p.relative_to(root)), p.stat().st_size) for p in (root / "videos").rglob("*.mp4"))
    return CACHE_ROOT / f"{root.name}-{hashlib.sha1(info + json.dumps(stamp).encode()).hexdigest()[:10]}"


def _encode_file(video: str, out: str, quality: int) -> tuple[list[int], list[int]]:
    import av
    import cv2

    cv2.setNumThreads(1)
    starts, sizes, pos = [], [], 0
    with av.open(video) as container, open(out, "wb") as f:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, quality])
            assert ok
            f.write(jpg.tobytes())
            starts.append(pos)
            sizes.append(len(jpg))
            pos += len(jpg)
    return starts, sizes


def build(root: Path, workers: int = 16, quality: int = 92) -> Path:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    out = cache_dir(root)
    if (out / "done.json").exists():
        return out
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    lock = open(CACHE_ROOT / f"{out.name}.lock", "w")  # two trainings that start together: one writes, the other waits (released at exit)
    fcntl.flock(lock, fcntl.LOCK_EX)
    if (out / "done.json").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    t0 = time.time()
    meta = LeRobotDatasetMetadata(f"local/{root.name}", root=root)
    files, jobs = {}, []
    for key in meta.video_keys:
        for ep in range(meta.total_episodes):
            path = str(root / meta.get_video_file_path(ep, key))
            if path not in files:
                files[path] = len(files)
                jobs.append((path, str(out / f"{files[path]:04d}.bin"), quality))
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        chunks = list(pool.map(_encode_file, *zip(*jobs)))
    index = {}
    for key in meta.video_keys:
        file_id, start, size = (np.zeros(meta.total_frames, dtype=np.int64) for _ in range(3))
        for ep in range(meta.total_episodes):
            row = meta.episodes[ep]
            a, b = row["dataset_from_index"], row["dataset_to_index"]
            f = files[str(root / meta.get_video_file_path(ep, key))]
            first = round(row[f"videos/{key}/from_timestamp"] * meta.fps)
            s, z = chunks[f]
            if first + (b - a) > len(s):
                raise RuntimeError(f"{key}, episode {ep}: the video has {len(s)} frames, {first + b - a} are needed")
            file_id[a:b], start[a:b], size[a:b] = f, s[first : first + b - a], z[first : first + b - a]
        index[key] = np.stack([file_id, start, size])
    np.savez(out / "index.npz", **{k.replace("/", "|"): v for k, v in index.items()})
    total = sum(p.stat().st_size for p in out.glob("*.bin"))
    (out / "done.json").write_text(json.dumps({"root": str(root), "quality": quality, "files": len(jobs), "bytes": total}))
    print(f"[frames] {root.name}: {meta.total_frames} frames x {len(meta.video_keys)} cameras, {total / 2**30:.2f} GiB in {out}, "
          f"{time.time() - t0:.0f} s", flush=True)
    return out


class FrameCache:
    """``get(key, frames)`` -> uint8 array (len(frames), H, W, 3), RGB, for absolute frame numbers of the dataset."""

    def __init__(self, root: Path, threads: int = 8, workers: int = 16) -> None:
        folder = build(Path(root), workers=workers)
        with np.load(folder / "index.npz") as z:
            self.index = {k.replace("|", "/"): z[k] for k in z.files}
        self.bins = [np.memmap(p, dtype=np.uint8, mode="r") for p in sorted(folder.glob("*.bin"))]
        self.pool = ThreadPoolExecutor(threads)

    def _one(self, job) -> None:
        import cv2

        out, f, start, size = job
        cv2.cvtColor(cv2.imdecode(self.bins[f][start : start + size], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB, dst=out)

    def get(self, key: str, frames: np.ndarray, out: np.ndarray) -> np.ndarray:
        f, s, z = self.index[key][:, frames]
        list(self.pool.map(self._one, zip(out, f, s, z)))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--remove", action="store_true")
    args = ap.parse_args()
    if args.remove:
        shutil.rmtree(cache_dir(args.root), ignore_errors=True)
    else:
        print(build(args.root, args.workers, args.quality))


if __name__ == "__main__":
    main()
