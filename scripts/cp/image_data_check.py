"""Is a freshly recorded image dataset usable? Run on the first episodes before hours of recording.

Loads the dataset with LeRobot as the training does and checks, for up to --episodes episodes:
  format    LeRobot v3, 60 fps, joint state 9, action 8, front and wrist video 480 x 640, object positions
  images    both cameras deliver a picture (not black, not flat) in the first, middle and last frame, and it changes
  arm       the joints follow the commanded joints (median distance at most --max_lag rad)
  gripper   the fingers are open after an open command and narrower after a close command
  outcome   the last recorded positions are at most --slack from the evaluation's success term (the step that succeeds
            is the one after the last stored frame)
Writes a contact sheet (first, first closing, last frame per episode; front and wrist) for a look by eye. Exit code 1 if a
check fails.

Usage: python scripts/cp/image_data_check.py <dataset folder> --out outputs/figures/pilot.png [--episodes 6]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CAMS = ("observation.images.front", "observation.images.wrist")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--max_lag", type=float, default=0.06)
    ap.add_argument("--slack", type=float, default=0.02)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    try:  # torchcodec is installed but cannot be loaded where the machine lacks its shared libraries (NPP, FFmpeg)
        import torchcodec  # noqa: F401

        backend = "torchcodec"
    except Exception:
        backend = "pyav"
    ds = LeRobotDataset(f"local/{a.dataset.name}", root=a.dataset, video_backend=backend)
    f, bad = ds.meta.features, []

    def check(name: str, ok: bool, text: str) -> None:
        print(f"[{'ok' if ok else 'FAILED'}] {name}: {text}", flush=True)
        if not ok:
            bad.append(name)

    shapes = {k: tuple(f[k]["shape"]) for k in ("observation.state", "action", *CAMS) if k in f}
    want = {"observation.state": (9,), "action": (8,), CAMS[0]: (480, 640, 3), CAMS[1]: (480, 640, 3)}
    check("format", shapes == want and ds.meta.fps == 60, f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, {ds.meta.fps} fps, {shapes}")
    names = [k.split(".", 1)[1] for k in f if k.startswith("object_position.")]
    check("object positions", bool(names), f"{names}")
    table = ds.hf_dataset.with_format("numpy")
    q, act, ep = (np.asarray(table[k]) for k in ("observation.state", "action", "episode_index"))
    rows, stds, change, lag, wide, closed, miss = [], [], [], [], [], [], []
    for e in range(min(a.episodes, ds.meta.total_episodes)):
        idx = np.flatnonzero(ep == e)
        s, u = q[idx], act[idx]
        close = np.flatnonzero(u[:, 7] < 0)
        picks = [0, int(close[0]) if len(close) else len(idx) // 2, len(idx) - 1]
        frames = [ds[int(idx[p])] for p in picks]
        pics = {c: [(x[c].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for x in frames] for c in CAMS}
        for c in CAMS:
            stds += [p.std() for p in pics[c]]
            change.append(np.abs(pics[c][0].astype(int) - pics[c][2]).mean())
        rows.append(np.concatenate([p for c in CAMS for p in pics[c]], axis=1)[::3, ::3])
        lag.append(np.median(np.abs(u[:-6, :7] - s[6:, :7]).max(axis=1)))
        fingers = s[:, 7:].sum(axis=1)
        held = lambda sign: [i for i in range(40, len(u)) if (sign(u[i - 40 : i, 7])).all()]  # noqa: E731
        wide += list(fingers[held(lambda v: v >= 0)])
        closed += list(fingers[held(lambda v: v < 0)])
        if set(names) == {"fork", "knife"}:
            for o, side in (("fork", -0.12), ("knife", 0.12)):
                d = np.abs(np.asarray(table[int(idx[-1])][f"object_position.{o}"])[:2] - [7.0 + side, 2.9]) - 0.05
                miss.append(max(d.max(), 0.0))
    check("images", min(stds) > 5 and min(change) > 0.5, f"smallest contrast {min(stds):.1f}, smallest change from first to last frame {min(change):.2f} (grey levels)")
    check("arm", max(lag) <= a.max_lag, f"median joint distance to the command after 6 frames: {max(lag):.3f} rad at most")
    check("gripper", bool(wide) and bool(closed) and np.median(closed) < np.median(wide) - 0.01,
          f"finger opening {np.median(wide) if wide else float('nan'):.3f} m after open, {np.median(closed) if closed else float('nan'):.3f} m after close")
    if miss:
        check("outcome", max(miss) <= a.slack, f"largest distance outside a goal square in the last frame {100 * max(miss):.1f} cm")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows)).save(a.out)
    print(f"DATA_CHECK {'OK' if not bad else 'FAILED: ' + ', '.join(bad)}; contact sheet {a.out}", flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
