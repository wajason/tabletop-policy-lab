"""What do the demonstrations command while the hand goes down to a piece, height by height?

A policy that observes joint positions imitates the average command it saw at a hand height. If the demonstrator brakes
according to its velocity, that average can point up while the hand is still above the piece, and the policy then stops
there. For every descent to a piece (open fingers, until
the gripper closes) and every descent with a piece (closed fingers, until it opens) this script bins the frames by the
height of the hand above the table and reports the commanded height minus the actual one.

Usage: uv run --no-sync python scripts/cp/descent_lead.py DATASET_ROOT [DATASET_ROOT ...] [--json FILE]
    (cutlery datasets of the low-dim track; the hand pose comes from forward kinematics of state and action)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wrist_view import hand_pose  # noqa: E402

BASE_Z, TABLE_Z = 0.6, 0.7089  # m, robot base and table top of the cutlery scene
EDGES = {"pick": (11.2, 11.5, 11.8, 12.2, 12.6, 13.2, 14.0, 15.0, 16.5),  # cm above the table, where the fingertips touch
         "place": (11.2, 11.5, 11.8, 12.2, 12.6, 13.2, 14.0, 16.0, 18.0, 20.0, 24.0)}  # it at 11.2
TOP = {"pick": 17.5, "place": 24.0}  # cm, a descent starts at most this high
LONGEST = 250  # and this many frames before the gripper changes
RISE = 0.3  # cm; going back in time, a descent begins where the hand was this much lower than later on


def hand_height(joints: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Height of the hand above the table in cm for (n, >= 7) joint positions."""
    z = [hand_pose(torch.from_numpy(joints[i:i + chunk, :7]).double())[:, 2, 3] for i in range(0, len(joints), chunk)]
    return 100 * (torch.cat(z).numpy() + BASE_Z - TABLE_Z)


def load(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [pq.read_table(f, columns=["observation.state", "action", "episode_index"]) for f in sorted((root / "data").rglob("*.parquet"))]
    q, a = (np.concatenate([np.stack(t[k].to_numpy(zero_copy_only=False)) for t in parts]) for k in ("observation.state", "action"))
    return q, a, np.concatenate([t["episode_index"].to_numpy() for t in parts])


def descents(height: np.ndarray, gripper: np.ndarray, episode: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(mask of the frames that belong to a descent, heights at the command that ends it). ``gripper``: >= 0 opens."""
    during = gripper >= 0 if kind == "pick" else gripper < 0
    keep, ends = np.zeros(len(height), bool), []
    bounds = np.r_[np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]]), len(episode)]
    for s, n in zip(bounds[:-1], bounds[1:]):
        for j in np.flatnonzero(during[s:n - 1] & ~during[s + 1:n]) + 1 + s:
            m, top = j, height[j]
            while m > s and during[m - 1] and top - RISE < height[m - 1] < TOP[kind] and j - m < LONGEST:
                m -= 1
                top = max(top, height[m])
            keep[m:j] = True
            ends.append(height[j])
    return keep, np.array(ends)


def report(root: Path) -> dict:
    q, a, e = load(root)
    h = hand_height(q)
    lead = hand_height(a) - h
    out = {"dataset": root.name, "episodes": len(np.unique(e))}
    for kind, edges in EDGES.items():
        keep, ends = descents(h, a[:, 7], e, kind)
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            x = lead[keep & (h >= lo) & (h < hi)]
            if len(x) >= 50:
                bins.append({"from_cm": lo, "to_cm": hi, "frames": len(x), "lead_cm": {p: float(np.percentile(x, p)) for p in (10, 50, 90)},
                             "share_commanded_up": float((x > 0.05).mean())})
        out[kind] = {"descents": len(ends), "end_height_cm": {p: float(np.percentile(ends, p)) for p in (10, 50, 90)}, "bins": bins}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = [report(d) for d in args.datasets]
    for r in out:
        for kind in EDGES:
            d = r[kind]
            c = d["end_height_cm"]
            print(f"{r['dataset']}: {r['episodes']} episodes, {d['descents']} descents to {kind}, ending at {c[50]:.2f} cm (p10 {c[10]:.2f}, p90 {c[90]:.2f})")
            for b in d["bins"]:
                v = b["lead_cm"]
                print(f"  {b['from_cm']:5.1f}-{b['to_cm']:4.1f} cm  frames {b['frames']:6d}  commanded minus actual {v[50]:+.2f} cm"
                      f" (p10 {v[10]:+.2f}, p90 {v[90]:+.2f})  commanded upward in {100 * b['share_commanded_up']:.1f}%")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
