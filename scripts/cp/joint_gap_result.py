"""Do the pieces have to be recorded close together? Result of the close-pair experiment, by the design fixed before any run.

Two datasets of 288 low-dimensional episodes have the same number of episodes in every cell of the fork's area, in every
cell of the knife's area and for every phrase (joint_gap_subsets.py). In one of them the pieces never start *close*: less
than 10 cm apart in x and in y. Two training seeds each, 512 episodes, the same start states for all four policies.
Primary comparison: close starts, seed 1000. Seed 2000 repeats it. Secondary: all other starts.

Usage: python scripts/cp/joint_gap_result.py [folder with cutlery_pair_{full,gap}[_s2000].jsonl]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import mcnemar_exact, wilson  # noqa: E402

CLOSE = 0.10  # m


def episodes(path: Path) -> list[tuple[str, bool, bool]]:
    """[(start state, close, success)] in the order of the evaluation."""
    out = []
    for e in map(json.loads, path.open(encoding="utf-8")):
        if e.get("type") == "episode":
            p = e["factors"]["object_position"]
            close = all(abs(p["fork"][k] - p["knife"][k]) < CLOSE for k in (0, 1))
            out.append((json.dumps([p, e["factors"]["lighting"], e.get("instruction")]), close, e["status"] == "succeeded"))
    return out


def result(folder: Path, suffix: str = "") -> dict:
    full, gap = (episodes(folder / f"cutlery_pair_{a}{suffix}.jsonl") for a in ("full", "gap"))
    if [x[0] for x in full] != [x[0] for x in gap]:
        raise ValueError("the two evaluations have different start states")
    out = {}
    for name, close in (("close", True), ("other", False)):
        pairs = [(a[2], b[2]) for a, b in zip(full, gap) if a[1] == close]
        only_full, only_gap = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
        out[name] = {"n": len(pairs), "full": sum(a for a, _ in pairs), "gap": sum(b for _, b in pairs), "only_full": only_full, "only_gap": only_gap,
                     "p": mcnemar_exact(only_full, only_gap)}
    return out


def summary(folder: Path) -> list[tuple[str, str]]:
    rows = []
    for suffix, seed in (("", 1000), ("_s2000", 2000)):
        if not (folder / f"cutlery_pair_gap{suffix}.jsonl").exists():
            continue
        for k, v in result(folder, suffix).items():
            rate = lambda x: f"{x}/{v['n']} = {100 * x / v['n']:.1f}%"  # noqa: B023, E731
            rows.append((f"{'Close' if k == 'close' else 'Other'} starts, training seed {seed}", f"recorded {rate(v['full'])}, not recorded {rate(v['gap'])}, p = {v['p']:.2g}"))
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results/lowdim"
    for name, value in summary(folder):
        print(f"{name:36s} {value}")
    for suffix in ("", "_s2000"):
        if (folder / f"cutlery_pair_gap{suffix}.jsonl").exists():
            for k, v in result(folder, suffix).items():
                print(suffix or "_s1000", k, v, [f"{100 * x:.1f}" for a in ("full", "gap") for x in wilson(v[a], v["n"])])
