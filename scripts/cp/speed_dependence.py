"""Does the demonstrator command by its speed? Evidence for one failure of the cutlery policies.

A policy that sees positions cannot copy a command that follows from the speed. For the last centimetres of every descent
(to a piece with open fingers, and with a piece) this script fits the commanded minus actual height of the hand by least
squares, from the height alone (quadratic) and from the height and the vertical speed, and prints the explained variance
(R2) of both. Two consecutive observations contain the speed in principle, so it also prints how small its trace is: the
largest change of a joint position between two steps after LeRobot's min-max normalisation, next to the spread of the
joint positions at the same heights.

Only for recordings without disturbances: there the command also depends on the sideways offset of the hand, which the fit
does not contain. A high R2 says nothing else about the quality of a demonstration.

Usage: uv run --no-sync python scripts/cp/speed_dependence.py DATASET_ROOT [...] [--json FILE]
    (cutlery datasets of the low-dim track; see descent_lead.py for the selection of the descents)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from descent_lead import descents, hand_height, load  # noqa: E402

BAND = {"pick": (11.8, 13.2), "place": (11.8, 14.0)}  # cm above the table; the fingertips touch it at 11.2
FPS = 60


def r2(y: np.ndarray, x: np.ndarray) -> float:
    """Explained variance of a least-squares fit of ``y`` on the columns of ``x``."""
    rest = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return float(1 - (rest**2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def explained(height: np.ndarray, speed: np.ndarray, lead: np.ndarray) -> tuple[float, float]:
    """R2 of the lead from the height, and from the height and the speed."""
    base = np.stack([np.ones_like(height), height, height**2], 1)
    return r2(lead, base), r2(lead, np.concatenate([base, speed[:, None], (speed * height)[:, None]], 1))


def analyse(root: Path) -> dict:
    q, a, episode = load(root)
    height, commanded = hand_height(q), hand_height(a)
    follows = np.r_[False, episode[1:] == episode[:-1]]  # the frame has a predecessor in its episode
    speed, change = np.zeros(len(height)), np.zeros((len(height), 7))
    half = (q[:, :7].max(0) - q[:, :7].min(0)) / 2
    speed[1:] = (height[1:] - height[:-1]) * FPS
    change[1:] = np.abs(q[1:, :7] - q[:-1, :7]) / half
    out = {"dataset": root.name}
    for kind, (low, high) in BAND.items():
        m = descents(height, a[:, 7], episode, kind)[0] & follows & (height >= low) & (height < high)
        by_height, by_both = explained(height[m], speed[m], (commanded - height)[m])
        out[kind] = {"frames": int(m.sum()), "from_cm": low, "to_cm": high, "r2_height": by_height, "r2_height_speed": by_both,
                     "speed_cm_s": {str(p): float(np.percentile(speed[m], p)) for p in (10, 50, 90)},
                     "joint_change_median": float(np.median(change[m].max(1))), "joint_spread": float((q[m, :7] / half).std(0).max())}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    results = [analyse(d) for d in args.datasets]
    print(f"{'dataset':42s}{'descent':>8s}{'frames':>8s}{'R2 height':>11s}{'+ speed':>9s}{'speed p10/p50/p90 cm/s':>26s}{'joint change':>14s}{'spread':>8s}")
    for r in results:
        for kind in BAND:
            x = r[kind]
            s = "/".join(f"{x['speed_cm_s'][k]:.1f}" for k in ("10", "50", "90"))
            print(f"{r['dataset']:42s}{kind:>8s}{x['frames']:8d}{x['r2_height']:11.3f}{x['r2_height_speed']:9.3f}{s:>26s}{x['joint_change_median']:14.4f}{x['joint_spread']:8.3f}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
