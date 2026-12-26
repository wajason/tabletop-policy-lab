"""Outcome classes of the instructed pick task, for both trace formats."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
import colorpick_report as C  # noqa: E402

TEXT = {"green_block": "pick up the bridge and place it into the storage box.", "red_block": "pick up the red object and place it into the storage box."}
OUT, IN = 0.0, 1.0   # x of a block outside or inside the fake box
# target, logged success, x of (green, blue, red) at the end, block at which the gripper first closes (None: never)
CASES = [("green_block", True, (OUT, OUT, OUT), 0, "success"),       # the trace ends before the block lands
         ("green_block", False, (OUT, IN, OUT), 1, "wrong_block"),
         ("red_block", False, (OUT, IN, IN), 2, "extra_block"),
         ("red_block", False, (OUT, OUT, IN), 2, "target_only"),
         ("red_block", False, (OUT, OUT, OUT), None, "none_in_box")]


def write(tmp_path, camera: bool):
    log = tmp_path / "r.jsonl"
    log.write_text("\n".join([json.dumps({"type": "header"})] + [
        json.dumps({"type": "episode", "episode": i, "status": "succeeded" if ok else "timeout", "instruction": TEXT[t]}) for i, (t, ok, *_) in enumerate(CASES)]))
    objects = ["blue_block", "green_block", "red_block"]   # another order than BLOCKS
    n = len(CASES)
    pos = np.zeros((n, 3, 3))
    near = np.full((n, 3, 3), 0.1)
    for i, (_, _, x, first, _) in enumerate(CASES):
        for b, v in zip(C.BLOCKS, x):
            pos[i, objects.index(b), 0] = v
        if first is None:
            near[i] = np.nan
        else:
            near[i, objects.index(C.BLOCKS[first])] = 0.01
    f = tmp_path / "t.npz"
    if not camera:
        np.savez(f, objects=np.array(objects), last_pos=pos, close_hand_obj=near)
        return log, f
    columns = [f"{o}.{k}" for o in objects for k in ("x", "y", "z", "qw", "qx", "qy", "qz")] + ["hand.x", "hand.y", "hand.z", "fingers"]
    last = np.zeros((n, len(columns)))
    closings = np.empty(n, dtype=object)
    for i in range(n):
        state = np.zeros(len(columns))
        for j, o in enumerate(objects):
            last[i, columns.index(f"{o}.x"):columns.index(f"{o}.x") + 3] = pos[i, j]
            state[columns.index(f"{o}.x"):columns.index(f"{o}.x") + 3] = near[i, j]
        closings[i] = np.zeros((0, len(columns) + 1)) if CASES[i][3] is None else np.concatenate([[5.0], state])[None]
    np.savez(f, objects=np.array(objects), columns=np.array(columns), last=last, closings=closings)
    return log, f


@pytest.mark.parametrize("camera", [False, True])
def test_outcomes_and_grounding(tmp_path, monkeypatch, camera):
    monkeypatch.setattr(C, "block_in_box", lambda p: p[:, 0] > 0.5)
    out = C.report(*write(tmp_path, camera))
    want = [c[4] for c in CASES]
    assert out["outcomes"] == {k: want.count(k) for k in ("success", "wrong_block", "extra_block", "target_only", "none_in_box")}
    assert out["by_target"]["green_block"]["success"] == 1 and out["by_target"]["green_block"]["runs"] == 2
    g = out["grounding"]
    assert (g["episodes_with_a_closing"], g["target_first"]) == (4, 3)


@pytest.mark.parametrize("height, held", [(0.40, 0), (0.55, 1)])
def test_target_still_in_the_air_when_the_time_is_up(tmp_path, monkeypatch, height, held):
    monkeypatch.setattr(C, "block_in_box", lambda p: p[:, 0] > 0.5)
    log, f = write(tmp_path, False)
    d = dict(np.load(f, allow_pickle=True))
    d["last_pos"][4, list(d["objects"]).index("red_block"), 2] = height   # the last case: nothing in the box
    np.savez(f, **d)
    assert C.report(log, f)["held_at_end"] == held
