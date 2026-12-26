"""Outcome analysis of the ordered task HCIS-ToyColorSequence-SingleArm-v0 (two named blocks into the box, in the stated order).

Reads a rollout log (outcome and instruction per episode) and its trace, which holds the step at which every block was in the box
for the first time (entry_steps) and the last positions. Every episode has one outcome, the first that applies:

    success         the log says so
    wrong_order     the second block was in the box before the first had been
    third_block     the block that is not named was in the box
    not_put_down    both named blocks entered in the right order, but not released or at rest within the time limit, or one left again
    only_first      only the first named block was in the box
    none_in_box     no block was in the box

It also reports the success rate per ordered pair, per wording and, with --seen, separately for the pairs that were in the
training data and those that were not; and how often the first closing was at the first block (a random choice gives 1/3).
With --against another log of the same start states it adds the paired comparison (exact McNemar test).

Usage: python scripts/cp/sequence_report.py ROLLOUT.jsonl TRACE.npz [--seen g>b,b>r] [--against OTHER.jsonl] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colorpick_report import BLOCKS, positions  # noqa: E402
from eval_success import pair_of  # noqa: E402
from stats import mcnemar_exact, wilson  # noqa: E402

OUTCOMES = ("success", "wrong_order", "third_block", "not_put_down", "only_first", "none_in_box")


def classify(entry: np.ndarray, first: int, second: int, success: bool) -> str:
    """entry: step at which each of the three blocks was first in the box, -1 = never."""
    if success:
        return "success"
    third = 3 - first - second
    if entry[second] >= 0 and not 0 <= entry[first] <= entry[second]:
        return "wrong_order"
    if entry[third] >= 0:
        return "third_block"
    if entry[first] >= 0:
        return "not_put_down" if entry[second] >= 0 else "only_first"
    return "none_in_box"


def rate(rows: list[dict]) -> dict:
    k, n = sum(r["outcome"] == "success" for r in rows), len(rows)
    return {"success": k, "runs": n, "wilson95": wilson(k, n) if n else None}


def episodes(rollout: Path) -> list[dict]:
    rows = [json.loads(line) for line in rollout.open()]
    return [r for r in rows if r.get("type") == "episode"]


def report(rollout: Path, trace: Path, seen: set[str] | None = None, against: Path | None = None) -> dict:
    eps, data = episodes(rollout), np.load(trace, allow_pickle=True)
    entry, closing = data["entry_steps"], np.linalg.norm(positions(trace)[1], axis=2)
    if len(eps) != len(entry):
        raise SystemExit(f"{len(eps)} episodes in the log but {len(entry)} in the trace")
    rows = []
    for e, at, near in zip(eps, entry, closing):
        pair = pair_of(e["instruction"])
        first, second = (BLOCKS.index(b) for b in pair)
        rows.append({"pair": ">".join(b[0] for b in pair), "wording": "colour" if "object" in e["instruction"] else "name",
                     "outcome": classify(at, first, second, e["status"] == "succeeded"),
                     "closed_at_first": bool(near.argmin() == first) if np.isfinite(near).all() else None})
    out = {**rate(rows), "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES},
           "by_pair": {p: rate([r for r in rows if r["pair"] == p]) for p in sorted({r["pair"] for r in rows})},
           "by_wording": {w: rate([r for r in rows if r["wording"] == w]) for w in ("name", "colour")}}
    closed = [r["closed_at_first"] for r in rows if r["closed_at_first"] is not None]
    out["first_closing_at_first_block"] = {"yes": sum(closed), "runs": len(closed)}
    if seen:
        out["seen_pairs"], out["unseen_pairs"] = (rate([r for r in rows if (r["pair"] in seen) == s]) for s in (True, False))
        out["unseen_outcomes"] = {o: sum(r["outcome"] == o for r in rows if r["pair"] not in seen) for o in OUTCOMES}
    if against:
        other = episodes(against)
        if [e["instruction"] for e in eps] != [e["instruction"] for e in other]:
            raise SystemExit("the two logs do not have the same episodes")
        a, b = ([e["status"] == "succeeded" for e in x] for x in (eps, other))
        better, worse = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        out["paired"] = {"against": str(against), "only_this": better, "only_other": worse, "mcnemar_p": mcnemar_exact(better, worse)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollout", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--seen", default="", help="ordered pairs of the training data, e.g. g>b,b>r,r>g,b>g")
    ap.add_argument("--against", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    out = report(args.rollout, args.trace, set(filter(None, args.seen.split(","))), args.against)
    for key, value in out.items():
        print(f"{key}: {json.dumps(value)}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
