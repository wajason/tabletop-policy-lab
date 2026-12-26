"""Stages of an episode from a synthetic trace: grasps, lifts, placing, moved plate, instructed block."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from stage_report import report  # noqa: E402

TABLE = 0.71


def write(tmp_path: Path, objects, moves, closings, success, text, extra=(), last_plate=None):
    """moves: {object: [(from_frame, xyz), ...]}, frames at 10 Hz; closings: [(frame, hand xy)]."""
    n = 60
    cols = [f"{o}.{k}" for o in objects for k in ("x", "y", "z", "qw", "qx", "qy", "qz")] + ["hand.x", "hand.y", "hand.z", "fingers", *extra]
    traj = np.zeros((n, len(cols)), np.float32)
    for o, steps in moves.items():
        for f, p in steps:
            traj[f:, cols.index(f"{o}.x"):cols.index(f"{o}.x") + 3] = p
    if extra:
        traj[:, -3:] = [7.0, 2.9, 0.74]
        if last_plate is not None:
            traj[-5:, -3:] = [*last_plate, 0.74]
    rows = []
    for f, xy in closings:
        s = traj[f].copy()
        s[cols.index("hand.x"):cols.index("hand.x") + 2] = xy
        rows.append(np.concatenate([[6 * f], s]))
    np.savez(tmp_path / "t.npz", objects=np.array(objects), success=np.array([success]), steps=np.array([6 * n]), stage_columns=np.array(cols),
             stage_traj=traj, stage_traj_len=np.array([n]), stage_closings=np.array(rows, np.float32), stage_closings_len=np.array([len(rows)]))
    pos = {o: [float(v) for v in moves[o][0][1]] for o in objects}
    (tmp_path / "r.jsonl").write_text(json.dumps({"type": "header"}) + "\n" + json.dumps(
        {"type": "episode", "status": "succeeded" if success else "failed", "instruction": text,
         "factors": {"object_position": pos, "lighting": {"rect_light": [5000, 4500]}}}) + "\n")
    return report(tmp_path / "t.npz", tmp_path / "r.jsonl")


FORK = [(0, (7.05, 3.05, TABLE)), (15, (7.0, 3.0, TABLE + 0.1)), (25, (6.88, 2.9, TABLE))]
KNIFE = [(0, (6.95, 3.15, TABLE)), (45, (7.0, 3.0, TABLE + 0.1)), (55, (7.12, 2.9, TABLE))]


def test_clean_cutlery_episode(tmp_path: Path) -> None:
    r = write(tmp_path, ["fork", "knife"], {"fork": FORK, "knife": KNIFE}, [(12, (7.05, 3.05)), (42, (6.95, 3.15))], True, "", ("plate.x", "plate.y", "plate.z"))
    assert r["one_attempt_each"]["k"] == 1 and r["double_pick"]["k"] == 0 and r["plate_over_1cm"]["k"] == 0
    assert all(r[o][k]["k"] == 1 for o in ("fork", "knife") for k in ("first_grasp", "lifted", "one_lift", "in_goal", "on_table"))


def test_success_while_the_second_piece_is_still_carried(tmp_path: Path) -> None:
    """The public success term reads x and y only: in goal, not on the table, no placement error."""
    carried = [*KNIFE[:2], (55, (7.09, 2.94, TABLE + 0.09))]
    r = write(tmp_path, ["fork", "knife"], {"fork": FORK, "knife": carried}, [(12, (7.05, 3.05)), (42, (6.95, 3.15))], True, "", ("plate.x", "plate.y", "plate.z"))
    assert r["knife"]["in_goal"]["k"] == 1 and r["knife"]["on_table"]["k"] == 0 and r["knife"]["error_cm_median"] is None
    assert r["fork"]["on_table"]["k"] == 1


def test_missed_first_grasp_and_moved_plate(tmp_path: Path) -> None:
    closings = [(12, (7.05, 3.05)), (32, (6.95, 3.14)), (42, (6.95, 3.15))]
    r = write(tmp_path, ["fork", "knife"], {"fork": FORK, "knife": KNIFE}, closings, False, "", ("plate.x", "plate.y", "plate.z"), last_plate=(7.1, 2.9))
    assert r["knife"]["first_grasp"]["k"] == 0 and r["knife"]["lifted"]["k"] == 1 and r["fork"]["first_grasp"]["k"] == 1
    assert r["plate_over_3cm"]["k"] == 1 and r["one_attempt_each"]["k"] == 0
    assert r["fork"]["in_goal"]["k"] == 0  # the goal moved with the plate


def test_double_pick(tmp_path: Path) -> None:
    both = {"fork": FORK, "knife": [(0, (6.95, 3.15, TABLE)), (15, (7.0, 3.0, TABLE + 0.1)), (25, (7.12, 2.9, TABLE))]}
    r = write(tmp_path, ["fork", "knife"], both, [(12, (7.05, 3.05))], True, "", ("plate.x", "plate.y", "plate.z"))
    assert r["double_pick"]["k"] == 1


def test_colour_pick_target_and_distractors(tmp_path: Path) -> None:
    blocks = ["green_block", "blue_block", "red_block"]
    rest = {"green_block": [(0, (3.45, 0.82, 0.39))], "blue_block": [(0, (3.33, 0.82, 0.39))], "red_block": [(0, (3.39, 0.72, 0.39))]}
    inside = [(0, (3.39, 0.72, 0.39)), (15, (3.2, 0.8, 0.6)), (25, (3.0, 0.8, 0.40))]
    text = "pick up the triangle and place it into the storage box."
    r = write(tmp_path, blocks, rest | {"red_block": inside}, [(12, (3.39, 0.72))], True, text)
    assert r["target_selected_when_lifted"]["k"] == r["target_in_box"]["k"] == r["others_untouched"]["k"] == 1
    r = write(tmp_path, blocks, rest | {"red_block": inside}, [(12, (3.39, 0.72))], False, text.replace("triangle", "cylinder"))
    assert r["target_selected_when_lifted"]["k"] == 0 and r["target_in_box"]["k"] == 0 and r["others_outside_box"]["k"] == 0
