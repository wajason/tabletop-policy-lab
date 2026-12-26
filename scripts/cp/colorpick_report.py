"""Outcome analysis of the instructed pick (pick the block the instruction names).

Reads a rollout log (outcome and instruction per episode) and its trace (block positions, same episode order). Successes
are those of the log. The trace ends one step before a success, when the block still falls, so the positions classify only
the failures:

    wrong_block    one or more blocks in the box, not the target    -> the instruction was not followed
    extra_block    the target and another block                     -> right block, but not only it
    target_only    the target is in the box in the last step, but the log has no success
    none_in_box    no block                                         -> manipulation failure
      held_at_end  of these: the target is still more than 10 cm above the table in the last step, so the robot grasped the
                   right block, carried it and did not let go of it within the time limit

It also reports the success rate per target block and per reference form (name or colour), and the grounding accuracy: the
share of episodes in which the target is the block nearest to the hand when the gripper closes for the first time (1/3 for
a policy that picks a block at random). It does not depend on whether the grasp holds.

Usage: python scripts/cp/colorpick_report.py ROLLOUT.jsonl TRACE.npz [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_success import block_in_box  # noqa: E402
from stats import wilson  # noqa: E402

TABLE_Z, HELD = 0.3639, 0.10  # m
BLOCKS = ("green_block", "blue_block", "red_block")
REFERENCES = {"green_block": {"name": "bridge", "color": "green object"},
              "blue_block": {"name": "cylinder", "color": "blue object"},
              "red_block": {"name": "triangle", "color": "red object"}}


def parse_target(text: str) -> tuple[str | None, str | None]:
    """(block, form) of the longest reference phrase in the instruction."""
    best = (None, None, 0)
    for block, forms in REFERENCES.items():
        for form, phrase in forms.items():
            if phrase in text and len(phrase) > best[2]:
                best = (block, form, len(phrase))
    return best[0], best[1]


def classify(in_box: np.ndarray, target: int, success: bool) -> str:
    if success:
        return "success"
    others = np.delete(in_box, target).any()
    if in_box[target]:
        return "extra_block" if others else "target_only"
    return "wrong_block" if others else "none_in_box"


def positions(trace: Path) -> tuple[np.ndarray, np.ndarray]:
    """Last block positions (episodes, 3, xyz) and hand-to-block vectors (xy) at the first closing, NaN without one.
    Reads the traces of rollout_lowdim.py and of rollout_traced.py (camera policies)."""
    d = np.load(trace, allow_pickle=True)
    objects = [str(o) for o in d["objects"]]
    if "last_pos" in d:
        order = [objects.index(b) for b in BLOCKS]
        return d["last_pos"][:, order], d["close_hand_obj"][:, order, :2]
    col = {str(c): i for i, c in enumerate(d["columns"])}
    block = [[col[f"{b}.{k}"] for k in "xyz"] for b in BLOCKS]
    hand = [col["hand.x"], col["hand.y"]]
    first = np.full((len(d["last"]), len(BLOCKS), 2), np.nan)
    for i, c in enumerate(d["closings"]):
        if len(c):
            state = np.asarray(c, dtype=np.float64)[0, 1:]   # column 0 is the step
            first[i] = state[block][:, :2] - state[hand]
    return d["last"][:, block], first


def report(rollout: Path, trace: Path) -> dict:
    eps = [json.loads(line) for line in rollout.open()]
    eps = [e for e in eps if e.get("type") == "episode"]
    last, first = positions(trace)
    if len(eps) != len(last):
        raise SystemExit(f"{len(eps)} episodes in the log but {len(last)} in the trace")
    in_box = np.stack([block_in_box(last[:, i]) for i in range(len(BLOCKS))], axis=1)
    closing = np.linalg.norm(first, axis=2)
    rows = []
    for i, e in enumerate(eps):
        block, form = parse_target(e.get("instruction", ""))
        t = BLOCKS.index(block)
        rows.append({"target": block, "form": form, "success": e["status"] == "succeeded",
                     "outcome": classify(in_box[i], t, e["status"] == "succeeded"),
                     "held": bool(last[i, t, 2] > TABLE_Z + HELD),
                     "first": BLOCKS[int(closing[i].argmin())] if np.isfinite(closing[i]).all() else None})
    n = len(rows)
    out = {"episodes": n, "outcomes": {}, "by_target": {}, "by_form": {}}
    for k in ("success", "wrong_block", "extra_block", "target_only", "none_in_box"):
        out["outcomes"][k] = sum(r["outcome"] == k for r in rows)
    out["held_at_end"] = sum(r["outcome"] == "none_in_box" and r["held"] for r in rows)
    for key, values in (("by_target", BLOCKS), ("by_form", ("name", "color"))):
        field = "target" if key == "by_target" else "form"
        for v in values:
            sub = [r for r in rows if r[field] == v]
            k = sum(r["success"] for r in sub)
            out[key][v] = {"success": k, "runs": len(sub), "wilson95": wilson(k, len(sub)) if sub else None}
    closed = [r for r in rows if r["first"]]
    hit = sum(r["first"] == r["target"] for r in closed)
    out["grounding"] = {"episodes_with_a_closing": len(closed), "target_first": hit,
                        "accuracy": hit / len(closed) if closed else None, "chance": 1 / 3,
                        "wilson95": wilson(hit, len(closed)) if closed else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    out = report(args.rollout, args.trace)
    n = out["episodes"]
    print(f"{n} episodes")
    for k, v in out["outcomes"].items():
        print(f"  {k:<12} {v:4d}  {v / n * 100:5.1f}%")
    print(f"    held_at_end {out['held_at_end']:3d}  (of none_in_box: the target was still in the hand, in the air, when the time was up)")
    for key in ("by_target", "by_form"):
        for v, s in out[key].items():
            if s["runs"]:
                lo, hi = s["wilson95"]
                print(f"  {key[3:]} {v:<12} {s['success']}/{s['runs']} = {s['success'] / s['runs'] * 100:.1f}% "
                      f"[{lo * 100:.1f}, {hi * 100:.1f}]")
    g = out["grounding"]
    if g["accuracy"] is not None:
        print(f"  grounding: the gripper first closes at the target in {g['target_first']}/{g['episodes_with_a_closing']}"
              f" = {g['accuracy'] * 100:.1f}% (chance 33.3%)")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
