"""Two cutlery datasets of equal size with the same start positions of each piece, one without close pairs.

A start is *close* when fork and knife are less than NEAR apart along x and along y. From one large recording this picks
  jfull  close pairs as often as in the recording
  jgap   no close pair at all
Both have exactly the same number of episodes in every cell of the fork, in every cell of the knife and with each form of
the instruction, so Object Poses and Object Properties cannot tell them apart. Only Object Relation can.

Usage (needs scipy for the selection):
  uv run --with scipy python scripts/cp/joint_gap_subsets.py POOL OUT_PREFIX [--episodes 288] [--seed 0]
Writes datasets/local/<OUT_PREFIX>_{jfull,jgap}. With --list FILE it only writes the chosen episodes to FILE; with
--from_list FILE it only cuts the datasets, without scipy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("datasets/local")
NEAR = 0.10                                                   # m, along x and along y
FORK, KNIFE = (6.97, 7.13, 3.0, 3.13, 4, 3), (6.87, 7.03, 3.07, 3.23, 4, 4)   # my_specs/cutlery_arrangement/object_pose.ttl


def close(fork: np.ndarray, knife: np.ndarray) -> np.ndarray:
    """True where the two pieces start less than NEAR apart along x and along y; arrays of shape (n, 2 or 3)."""
    return (np.abs(np.asarray(fork)[:, :2] - np.asarray(knife)[:, :2]) < NEAR).all(axis=1)


def cell(p: np.ndarray, area: tuple) -> np.ndarray:
    """Index of the grid cell of every start, -1 outside the area."""
    x0, x1, y0, y1, w, h = area
    i, j = np.floor((p[:, 0] - x0) / (x1 - x0) * w).astype(int), np.floor((p[:, 1] - y0) / (y1 - y0) * h).astype(int)
    return np.where((i >= 0) & (i < w) & (j >= 0) & (j < h), i * h + j, -1)


def starts(root: Path) -> dict[str, np.ndarray]:
    """episode, fork, knife and instruction index of every episode's first frame."""
    out: dict[str, list] = {"episode": [], "fork": [], "knife": [], "task": []}
    for f in sorted(root.glob("data/**/*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "frame_index", "task_index", "object_position.fork", "object_position.knife"])
        first = np.asarray(t["frame_index"]) == 0
        out["episode"].append(np.asarray(t["episode_index"])[first])
        out["task"].append(np.asarray(t["task_index"])[first])
        for o in ("fork", "knife"):
            out[o].append(np.stack(t[f"object_position.{o}"].to_numpy(zero_copy_only=False))[first][:, :2])
    return {k: np.concatenate(v) for k, v in out.items()}


def select(fork: np.ndarray, knife: np.ndarray, task: np.ndarray, n: int, seed: int) -> dict[str, np.ndarray]:
    """Rows of jfull and jgap: two choices of n rows with equal counts per fork cell, knife cell and instruction."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    f, k, near = cell(fork, FORK), cell(knife, KNIFE), close(fork, knife)
    usable = (f >= 0) & (k >= 0)
    groups = [f == c for c in range(12)] + [k == c for c in range(16)] + [task == c for c in np.unique(task)]
    m, share = len(f), near[usable].mean()
    A, lo, hi = [], [], []
    zero = np.zeros(m)
    for g in groups:                                            # the same count in both datasets
        A.append(np.concatenate([g, -g.astype(float)])); lo.append(0); hi.append(0)
    for a, b in ((0, 1), (1, 0)):                               # n rows each
        A.append(np.concatenate([np.ones(m) * a, np.ones(m) * b])); lo.append(n); hi.append(n)
    A.append(np.concatenate([near, zero])); lo.append(round(share * n)); hi.append(round(share * n))
    top = np.concatenate([usable, usable & ~near]).astype(float)
    r = milp(np.random.default_rng(seed).random(2 * m), constraints=LinearConstraint(np.array(A, float), lo, hi), integrality=np.ones(2 * m), bounds=Bounds(0, top))
    if not r.success:
        raise SystemExit(f"no selection with equal counts: {r.message}")
    x = r.x > 0.5
    return {"jfull": np.flatnonzero(x[:m]), "jgap": np.flatnonzero(x[m:])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--episodes", type=int, default=288)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--from_list", type=Path)
    a = ap.parse_args()
    s = starts(ROOT / a.pool)
    if a.from_list:
        chosen = {k: np.array(v) for k, v in json.loads(a.from_list.read_text()).items()}
    else:
        chosen = {k: s["episode"][v] for k, v in select(s["fork"], s["knife"], s["task"], a.episodes, a.seed).items()}
    order = {int(e): i for i, e in enumerate(s["episode"])}
    count = {}
    for name, eps in chosen.items():
        i = np.array([order[int(e)] for e in eps])
        count[name] = [np.bincount(cell(s["fork"][i], FORK), minlength=12), np.bincount(cell(s["knife"][i], KNIFE), minlength=16), np.bincount(s["task"][i])]
        print(f"{name}: {len(i)} episodes, {int(close(s['fork'][i], s['knife'][i]).sum())} close pairs; fork cells {count[name][0].tolist()}, knife cells {count[name][1].tolist()}, instructions {count[name][2].tolist()}")
    assert all((x == y).all() for x, y in zip(*count.values())), "the two datasets differ in a count"
    if a.list:
        a.list.write_text(json.dumps({k: sorted(int(e) for e in v) for k, v in chosen.items()}))
        return
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{a.pool}", root=ROOT / a.pool)
    records = json.loads((ROOT / a.pool / "meta" / "collection.json").read_text())
    for name, eps in chosen.items():
        out = f"{a.out}_{name}"
        if (ROOT / out).exists():
            raise SystemExit(f"{ROOT / out} exists")
        keep = sorted(int(e) for e in eps)
        sub = delete_episodes(ds, sorted(set(range(ds.num_episodes)) - set(keep)), output_dir=ROOT / out, repo_id=f"local/{out}")
        note = f"{len(keep)} episodes of {a.pool}; " + ("no close pair" if name == "jgap" else "close pairs as often as in the recording")
        (ROOT / out / "meta" / "collection.json").write_text(json.dumps([dict(r, subset=note, episodes=keep) for r in records], indent=2))
        print(f"{out}: {sub.num_episodes} episodes, {sub.num_frames} frames")


if __name__ == "__main__":
    main()
