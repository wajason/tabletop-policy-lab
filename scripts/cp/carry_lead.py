"""Does the hand come to rest above the goal before it goes down with the piece?

A policy that sees only images and joint positions stops where the demonstrations command almost no motion. The camera policy
of the instructed pick task stood still above the box in all of its first failures. For every episode with one piece this script takes the
frames with closed fingers up to the release and reports, over the horizontal distance to the release point, how far the
command leads the hand; how many frames the hand spends almost at rest near the release point; and the release height.

Usage: uv run --no-sync python scripts/cp/carry_lead.py DATASET_ROOT [DATASET_ROOT ...] [--json FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from descent_lead import load  # noqa: E402
from wrist_view import hand_pose  # noqa: E402

EDGES = (0, 2, 4, 8, 12)   # cm, horizontal distance to the release point
ABOVE = 3.0                # cm: only frames at least this far above the release height
NEAR, REST = 5.0, 3.0      # cm and cm/s: "at rest near the release point"
LOW = 3.0                  # cm: released this far below the median height
HZ = 60


def hand(joints: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    return 100 * torch.cat([hand_pose(torch.from_numpy(joints[i:i + chunk, :7]).double())[:, :3, 3] for i in range(0, len(joints), chunk)]).numpy()


def report(root: Path) -> dict:
    q, a, episode = load(root)
    p, c, shut = hand(q), hand(a), a[:, 7] < 0
    lead, steps, rest, z = [[] for _ in EDGES[1:]], [[] for _ in EDGES[1:]], [], []
    for e in np.unique(episode):
        i = np.flatnonzero(episode == e)
        held = np.flatnonzero(shut[i])
        i = i[:held[-1] + 1][shut[i[:held[-1] + 1]]]
        end = p[i[-1]]
        d, up = np.linalg.norm(p[i, :2] - end[:2], axis=1), p[i, 2] - end[2] > ABOVE
        ahead = np.linalg.norm(c[i] - p[i], axis=1)
        speed = np.r_[np.inf, np.linalg.norm(np.diff(p[i], axis=0), axis=1) * HZ]
        for k, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            m = up & (d >= lo) & (d < hi)
            steps[k].append(int(m.sum()))
            if m.any():
                lead[k].append(float(np.median(ahead[m])))
        rest.append(int(((d < NEAR) & (speed < REST)).sum()))
        z.append(end[2])
    z = np.array(z)
    return {"dataset": root.name, "episodes": len(z),
            "bins": [{"from_cm": lo, "to_cm": hi, "lead_cm_median": round(float(np.median(v)), 2) if v else None, "frames_median": float(np.median(s))}
                     for lo, hi, v, s in zip(EDGES, EDGES[1:], lead, steps)],
            "frames_at_rest": {f"p{x}": float(np.percentile(rest, x)) for x in (50, 75, 90)},
            "episodes_released_low": int((z < np.median(z) - LOW).sum()), "release_height_cm": {f"p{x}": round(float(np.percentile(z, x)), 2) for x in (5, 50, 95)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = [report(r) for r in args.roots]
    for r in out:
        print(f"{r['dataset']}: {r['episodes']} episodes")
        for b in r["bins"]:
            print(f"  {b['from_cm']:2d} to {b['to_cm']:2d} cm from the release point: command {b['lead_cm_median']} cm ahead, {b['frames_median']:.0f} frames (medians over the episodes)")
        print(f"  frames slower than {REST:.0f} cm/s within {NEAR:.0f} cm: {r['frames_at_rest']}; released more than {LOW:.0f} cm below the median height: {r['episodes_released_low']}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
