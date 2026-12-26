"""How far each episode got: grasps, lifts, carrying, placing, and what else was moved. One report for every policy.

Reads the trace of an evaluation (rollout_lowdim.py --trace or rollout_traced.py --trace) and its rollout log, whose
success is the official one. Definitions, all from recorded positions:

  attempt       the gripper is told to close; it belongs to the object whose root is nearest to the hand in x and y
                among those not yet lifted by this attempt (the one lifted, if one is lifted)
  lifted        an object's root is more than LIFT above its resting height before the gripper opens again
  double pick   two objects are lifted in the same attempt
  first grasp   the first attempt that belongs to an object lifts it
  in goal       the object's last position is inside its goal (for cutlery relative to the plate's last position, x and y);
                true for both pieces of an official success, whose last 10 Hz sample lies just before it
  one lift      cutlery: in goal after having been lifted exactly once, so it was not dropped on the way
  on table      cutlery: in goal and lying on the table. The public success term reads x and y only, so its episodes end
                while the second piece is still carried over its square; only the evaluation with
                eval/cutlery_arrangement_putdown_eval.py shows whether both are put down, and where (placement error)
  plate moved   cutlery: the plate's last position is more than 1 cm / 3 cm from its start
  target ...    colour pick: the first object lifted is the one the instruction names; no other block is lifted or
                displaced by more than 2 cm; only the target is in the box

Usage: python scripts/cp/stage_report.py TRACE.npz ROLLOUT.jsonl [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colorpick_report import parse_target  # noqa: E402
from eval_success import CUTLERY_HALF_SIZE, CUTLERY_SIDE_OFFSET, block_in_box  # noqa: E402
from stats import wilson  # noqa: E402

LIFT, HZ = 0.03, 60
REST, ON_TABLE = {"fork": 0.705, "knife": 0.7125}, 0.015  # as in eval/cutlery_arrangement_putdown_eval.py


def load(path: Path) -> dict:
    """{columns, traj, closings, success, steps}; traj and closings are lists of arrays, one per episode."""
    with np.load(path, allow_pickle=True) as d:
        if "stage_columns" in d:
            out = {"columns": [str(c) for c in d["stage_columns"]]}
            for k in ("traj", "closings"):
                out[k] = np.split(d[f"stage_{k}"], np.cumsum(d[f"stage_{k}_len"])[:-1])
        elif "columns" in d:
            out = {"columns": [str(c) for c in d["columns"]], "traj": list(d["traj"]), "closings": list(d["closings"])}
        else:
            raise SystemExit(f"{path} has no trajectories; evaluate again with a current rollout script")
        return out | {"success": d["success"].astype(bool), "steps": d["steps"], "objects": [str(o) for o in d["objects"]],
                      "every": 6}


def episode(t: dict, i: int, target: str | None) -> dict:
    """Stages of one episode; ``target`` is the instructed block of the colour-pick task, None for cutlery."""
    objs, cols = t["objects"], {c: k for k, c in enumerate(t["columns"])}
    traj, clos = t["traj"][i], t["closings"][i]
    pos = np.stack([traj[:, [cols[f"{o}.{a}"] for a in "xyz"]] for o in objs], axis=1)  # (time, object, 3)
    start, last, frame = pos[0], pos[-1], np.arange(len(traj)) * t["every"]
    settled = int(np.searchsorted(frame, min(60, clos[0][0] if len(clos) else 60)))  # objects are dropped onto the table at the start
    ground = pos[min(settled, len(pos) - 1), :, 2]
    up = pos[:, :, 2] > ground + LIFT
    up[:settled] = False
    ends = [*(c[0] for c in clos[1:]), np.inf]
    attempts = []
    for c, end in zip(clos, ends):
        lifted = up[(frame >= c[0]) & (frame < end)].any(axis=0)
        hand = c[1:][[cols["hand.x"], cols["hand.y"]]]
        at = np.stack([c[1:][[cols[f"{o}.x"], cols[f"{o}.y"]]] for o in objs])
        order = np.linalg.norm(at - hand, axis=1)
        attempts.append({"object": int(np.argmin(np.where(lifted, order, np.inf) if lifted.any() else order)), "lifted": lifted, "step": int(c[0])})
    out = {"attempts": len(attempts), "double_pick": any(a["lifted"].sum() > 1 for a in attempts), "seconds": float(t["steps"][i]) / HZ}
    if target is None:
        plate = traj[:, [cols[f"plate.{a}"] for a in "xy"]] if "plate.x" in cols else np.full((len(traj), 2), [7.0, 2.9])
        goal = {"fork": plate[-1] + [-CUTLERY_SIDE_OFFSET, 0], "knife": plate[-1] + [CUTLERY_SIDE_OFFSET, 0]}
        out["plate_cm"] = float(100 * np.linalg.norm(plate[-1] - plate[0]))
    for k, o in enumerate(objs):
        mine = [a for a in attempts if a["object"] == k]
        lifts = [n for n, a in enumerate(attempts) if a["lifted"][k]]
        r = {"attempts": len(mine), "first_grasp": bool(mine and mine[0]["lifted"][k]), "lifted": bool(lifts)}
        if target is None:
            off = last[k, :2] - goal[o]
            r["in_goal"] = bool(t["success"][i] or (np.abs(off) <= CUTLERY_HALF_SIZE).all())
            r["on_table"] = bool((np.abs(off) <= CUTLERY_HALF_SIZE).all() and last[k, 2] < REST[o] + ON_TABLE)
            r["error_cm"] = float(100 * np.linalg.norm(off))
            r["one_lift"] = bool(len(lifts) == 1 and r["in_goal"])
        else:
            r["placed"] = bool(block_in_box(last[k][None])[0] or (t["success"][i] and o == target))
            r["moved"] = bool(r["lifted"] or np.linalg.norm(last[k, :2] - start[k, :2]) > 0.02)
        out[o] = r
    if target is not None:
        k, first = objs.index(target), next((int(np.flatnonzero(a["lifted"])[0]) for a in attempts if a["lifted"].any()), None)
        others = [o for o in objs if o != target]
        out |= {"any_lifted": first is not None, "target_first": first == k, "others_untouched": not any(out[o]["moved"] for o in others),
                "others_outside": not any(out[o]["placed"] for o in others)}
    return out


def rate(values) -> dict:
    k, n = int(np.sum(values)), len(values)
    return {"k": k, "n": n, "wilson95": wilson(k, n) if n else None}


def report(trace: Path, rollout: Path) -> dict:
    t = load(trace)
    log = [e for e in map(json.loads, rollout.open()) if e.get("type") == "episode"]
    assert len(log) == len(t["traj"]) == len(t["success"]), "the trace and the log hold different episodes"
    ok = np.array([e["status"] == "succeeded" for e in log])
    assert (ok == t["success"]).all(), "the trace and the log disagree on the outcomes"
    cutlery = set(t["objects"]) == {"fork", "knife"}
    targets = [None if cutlery else parse_target(e["instruction"])[0] for e in log]
    E = [episode(t, i, targets[i]) for i in range(len(log))]
    out = {"trace": str(trace), "success": rate(ok), "seconds_median_success": float(np.median([e["seconds"] for e, s in zip(E, ok) if s])) if ok.any() else None,
           "double_pick": rate([e["double_pick"] for e in E])}
    if cutlery:
        for o in ("fork", "knife"):
            out[o] = {k: rate([e[o][k] for e in E]) for k in ("first_grasp", "lifted", "one_lift", "in_goal", "on_table")}
            out[o]["error_cm_median"] = float(np.median([e[o]["error_cm"] for e in E if e[o]["on_table"]])) if any(e[o]["on_table"] for e in E) else None
        out |= {"one_attempt_each": rate([e["attempts"] == 2 and e["fork"]["first_grasp"] and e["knife"]["first_grasp"] for e in E]),
                "plate_over_1cm": rate([e["plate_cm"] > 1 for e in E]), "plate_over_3cm": rate([e["plate_cm"] > 3 for e in E])}
        gap = np.array([np.linalg.norm(np.subtract(*(e["factors"]["object_position"][o][:2] for o in ("fork", "knife")))) for e in log])
        out["success_by_distance"] = {n: rate(ok[(gap >= a) & (gap < b)]) for n, a, b in (("under 8 cm", 0, .08), ("8 to 12 cm", .08, .12), ("over 12 cm", .12, 9))}
        light = np.array([e["factors"]["lighting"]["rect_light"] for e in log])
        for name, col, edges in (("intensity", 0, (4333, 6167)), ("temperature", 1, (4167, 5333))):  # thirds of the public range
            g = np.digitize(light[:, col], edges)
            out[f"success_by_{name}"] = {n: rate(ok[g == j]) for j, n in enumerate(("low", "middle", "high"))}
    else:
        lifted = [e for e in E if e["any_lifted"]]
        out |= {"any_block_lifted": rate([e["any_lifted"] for e in E]), "target_selected_when_lifted": rate([e["target_first"] for e in lifted]),
                "target_first_grasp": rate([e[g]["first_grasp"] for e, g in zip(E, targets)]), "target_in_box": rate([e[g]["placed"] for e, g in zip(E, targets)]),
                "others_outside_box": rate([e["others_outside"] for e in E]), "others_untouched": rate([e["others_untouched"] for e in E]),
                "success_by_target": {o: rate([s for s, g in zip(ok, targets) if g == o]) for o in t["objects"]}}
    return out


def show(r: dict, indent: str = "") -> None:
    for k, v in r.items():
        if isinstance(v, dict) and "k" in v:
            print(f"{indent}{k:30s} {v['k']}/{v['n']}" + (f"  {100 * v['k'] / v['n']:.1f}%  [{100 * v['wilson95'][0]:.1f}, {100 * v['wilson95'][1]:.1f}]" if v["n"] else ""))
        elif isinstance(v, dict):
            print(f"{indent}{k}")
            show(v, indent + "  ")
        else:
            print(f"{indent}{k:30s} {v if not isinstance(v, float) else round(v, 2)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("rollout", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    result = report(a.trace, a.rollout)
    show(result)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
