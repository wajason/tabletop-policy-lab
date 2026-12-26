"""Every metric of one evaluation in one table: grasp, lift, retention, placement, scene, time, and success by coverage state.

Reads the log and the trace that rtx/eval.sh writes, and for the coverage part the start states of the training data.
Definitions beyond those of stage_report.py (all lengths from recorded positions, all rates with Wilson 95% intervals):

  first grasp    the first closing of the gripper at a piece lifts it by more than 3 cm
  lifted         the piece was lifted in this episode, by whichever attempt
  retained       of the lifts: the piece did not slip out of the closed gripper. It slipped when it came down more than SLIP
                 further than the hand while the fingers were less than OPEN wider than during the hold
  placement      each piece at the end of the episode inside its square beside the plate (blocks: in the box)
  joint          the success term of the evaluation file: both pieces placed. The rate of one piece never replaces it
  error          distance of a piece that lies on the table from the centre of its square. The public evaluation ends while
                 the second piece is still held above its square, so there it exists only for the first piece
  coverage       of the training data, by the requirements in my_specs/: *in distribution* = every factor and the relative
                 position of the pieces are covered; *joint gap* = every single factor is covered, only the relative
                 position is not; *outside* = the start of at least one piece, or the light, is not covered

Usage: python scripts/cp/evaluation_card.py TRACE.npz ROLLOUT.jsonl [--starts starts.csv] [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colorpick_report import parse_target  # noqa: E402
from stage_report import LIFT, episode, load, rate  # noqa: E402

OPEN, SLIP = 0.01, 0.02          # m: both fingers together; piece below its place in the hand
# the requirements of my_specs/cutlery_arrangement: x0, x1, y0, y1, cells along x and y, least number of episodes per cell
CELLS = {"fork": (6.97, 7.13, 3.0, 3.13, 4, 3, 3), "knife": (6.87, 7.03, 3.07, 3.23, 4, 4, 3),
         "light": (2000, 9000, 2700, 7000, 4, 3, 5), "offset": (0.0, 0.2, -0.2, 0.0, 4, 4, 3)}


def carried(t: dict, i: int, target: str | None) -> list[bool]:
    """For every lift of a piece (of the target, for the blocks): did it stay up until the gripper opened or the episode ended?"""
    col, traj, clos = {c: k for k, c in enumerate(t["columns"])}, t["traj"][i], t["closings"][i]
    frame, width, out = np.arange(len(traj)) * t["every"], traj[:, col["fingers"]], []
    ends = [*(c[0] for c in clos[1:]), np.inf]
    for o in t["objects"] if target is None else [target]:
        z = traj[:, col[f"{o}.z"]]
        rest = min(60, clos[0][0]) if len(clos) else 60
        ground = z[min(int(np.searchsorted(frame, rest)), len(z) - 1)]
        for c, end in zip(clos, ends):
            seg = np.flatnonzero((frame >= c[0]) & (frame < end))
            up = seg[z[seg] > ground + LIFT] if len(seg) else seg
            if not len(up):
                continue
            after = np.flatnonzero((np.arange(len(z)) > up[0]) & (z <= ground + LIFT))
            hold = np.median(width[up[: max(1, len(up) // 2)]])
            if not len(after):
                out.append(True)                                  # still up at the end of the episode
            else:                                                 # came down: with the hand, let go, or slipped out
                k = after[0]
                gap = traj[:, col["hand.z"]] - z
                with_hand = gap[k] < np.median(gap[up]) + SLIP
                out.append(bool(with_hand or width[max(0, k - 3): k + 1].max() > hold + OPEN))
    return out


def covered(points: np.ndarray, data: np.ndarray, area: tuple) -> np.ndarray:
    """True for points in a grid cell that holds at least the required number of rows of ``data``."""
    x0, x1, y0, y1, w, h, least = area

    def index(p):
        i, j = np.floor((p[:, 0] - x0) / (x1 - x0) * w).astype(int), np.floor((p[:, 1] - y0) / (y1 - y0) * h).astype(int)
        return i, j, (i >= 0) & (i < w) & (j >= 0) & (j < h)

    n = np.zeros((w, h), int)
    i, j, m = index(data)
    np.add.at(n, (i[m], j[m]), 1)
    i, j, m = index(points)
    out = np.zeros(len(points), bool)
    out[m] = n[i[m], j[m]] >= least
    return out


def read_starts(path: Path) -> dict[str, np.ndarray]:
    rows = [[float(x) for x in r] for r in list(csv.reader(path.open()))[1:]]
    a = np.array(rows)
    return {"fork": a[:, :2], "knife": a[:, 2:4], "light": a[:, 4:6], "offset": a[:, :2] - a[:, 2:4]}


def coverage_state(log: list[dict], data: dict[str, np.ndarray]) -> np.ndarray:
    """'in distribution', 'joint gap' or 'outside' for every episode of a cutlery evaluation."""
    p = {o: np.array([e["factors"]["object_position"][o][:2] for e in log]) for o in ("fork", "knife")}
    p |= {"offset": p["fork"] - p["knife"], "light": np.array([e["factors"]["lighting"]["rect_light"] for e in log])}
    c = {k: covered(p[k], data[k], CELLS[k]) for k in CELLS}
    single = c["fork"] & c["knife"] & c["light"]
    return np.where(single & c["offset"], "in distribution", np.where(single, "joint gap", "outside"))


def quantiles(x) -> dict | None:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()), "n": len(x)} if len(x) else None


def card(trace: Path, rollout: Path, starts: Path | None = None) -> dict:
    t = load(trace)
    log = [e for e in map(json.loads, rollout.open()) if e.get("type") == "episode"]
    ok = np.array([e["status"] == "succeeded" for e in log])
    assert len(log) == len(t["traj"]) and (ok == t["success"]).all(), "the trace and the log hold different episodes"
    cutlery = set(t["objects"]) == {"fork", "knife"}
    target = [None if cutlery else parse_target(e["instruction"])[0] for e in log]
    E = [episode(t, i, g) for i, g in enumerate(target)]
    lifts = [x for i, g in enumerate(target) for x in carried(t, i, g)]
    out = {"episodes": len(log), "joint_success": rate(ok), "double_pick": rate([e["double_pick"] for e in E]), "retained": rate(lifts),
           "seconds": quantiles([e["seconds"] for e, s in zip(E, ok) if s]), "one_grasp_each": rate([e["attempts"] == (2 if cutlery else 1) and s for e, s in zip(E, ok)])}
    if cutlery:
        for o in ("fork", "knife"):
            out[o] = {"first_grasp": rate([e[o]["first_grasp"] for e in E]), "lifted": rate([e[o]["lifted"] for e in E]), "placed": rate([e[o]["in_goal"] for e in E]),
                      "error_cm": quantiles([e[o]["error_cm"] for e in E if e[o]["on_table"]])}
        out["both_first_grasp"] = rate([e["fork"]["first_grasp"] and e["knife"]["first_grasp"] for e in E])
        cm = np.array([e["plate_cm"] for e in E])
        out["plate_cm"] = quantiles(cm) | {"over_1cm": rate(cm > 1), "over_3cm": rate(cm > 3)}
        if starts:
            s = coverage_state(log, read_starts(starts))
            out["coverage"] = {k: rate(ok[s == k]) for k in ("in distribution", "joint gap", "outside")}
    else:
        g = [e[b] for e, b in zip(E, target)]
        out |= {"target_first_grasp": rate([x["first_grasp"] for x in g]), "target_lifted": rate([x["lifted"] for x in g]), "target_placed": rate([x["placed"] for x in g]),
                "right_block_first": rate([e["target_first"] for e in E]), "others_untouched": rate([e["others_untouched"] for e in E]),
                "others_outside_box": rate([e["others_outside"] for e in E])}
    return out


def show(r: dict, name: str = "") -> None:
    for k, v in r.items():
        label = f"{name}{k}".replace("_", " ")
        if isinstance(v, dict) and "wilson95" in v:
            print(f"{label:32s} {v['k']}/{v['n']}" + (f" = {100 * v['k'] / v['n']:.1f}%  [{100 * v['wilson95'][0]:.1f}, {100 * v['wilson95'][1]:.1f}]" if v["n"] else ""))
        elif isinstance(v, dict) and "median" in v:
            print(f"{label:32s} median {v['median']:.2f}, 95th percentile {v['p95']:.2f}, largest {v['max']:.2f} (n = {v['n']})")
            show({a: b for a, b in v.items() if isinstance(b, dict)}, f"{k} ")
        elif isinstance(v, dict):
            show(v, f"{k}: ")
        elif v is not None:
            print(f"{label:32s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("rollout", type=Path)
    ap.add_argument("--starts", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    result = card(a.trace, a.rollout, a.starts)
    show(result)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
