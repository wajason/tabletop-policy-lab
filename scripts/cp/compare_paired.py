"""Paired comparison of policies evaluated from the same start states (validation runs with --paired).

Episodes are matched by their start (object positions and light), not by their number. A pair of logs is refused if
fewer than all of their episodes match, because an unpaired difference would then be tested as if it were paired.

Usage: python scripts/cp/compare_paired.py A.jsonl B.jsonl [C.jsonl ...]      every log against the first one
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import mcnemar_exact, wilson  # noqa: E402


def outcomes(path: Path) -> dict[tuple, bool]:
    """{start state: success}, the start rounded to 0.1 mm and 0.1 light units."""
    out = {}
    for e in map(json.loads, path.open()):
        if e.get("type") != "episode":
            continue
        f = e["factors"]
        key = tuple(round(x, 4) for o in sorted(f["object_position"]) for x in f["object_position"][o])
        key += tuple(round(x, 1) for o in sorted(f["lighting"]) for x in f["lighting"][o]) + (e.get("instruction"),)
        if key in out:
            raise ValueError(f"{path}: two episodes with the same start")
        out[key] = e["status"] == "succeeded"
    return out


def compare(a: dict, b: dict) -> dict:
    if a.keys() != b.keys():
        raise ValueError(f"only {len(a.keys() & b.keys())} of {len(a)} and {len(b)} starts are the same; not a paired evaluation")
    only_a, only_b = sum(a[k] and not b[k] for k in a), sum(b[k] and not a[k] for k in a)
    return {"n": len(a), "a": sum(a.values()), "b": sum(b.values()), "only_a": only_a, "only_b": only_b, "p": mcnemar_exact(only_a, only_b)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, nargs="+")
    logs = ap.parse_args().logs
    runs = [outcomes(p) for p in logs]
    for p, r in zip(logs, runs):
        lo, hi = wilson(sum(r.values()), len(r))
        print(f"{p.parent.name}/{p.stem}: {sum(r.values())}/{len(r)} ({100 * sum(r.values()) / len(r):.1f}%, 95% CI {100 * lo:.1f} to {100 * hi:.1f})")
    for p, r in zip(logs[1:], runs[1:]):
        c = compare(runs[0], r)
        print(f"  first against {p.parent.name}/{p.stem}: only the first succeeds {c['only_a']}, only the other {c['only_b']}, exact McNemar p = {c['p']:.4g}")
