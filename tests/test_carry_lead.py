"""scripts/cp/carry_lead.py on a synthetic recording: a hand that waits above the goal is told apart from one that does not."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/cp"))
import carry_lead  # noqa: E402


def episode(wait: int):
    """Hand path in cm: 20 cm sideways at 0.5 cm per frame, `wait` frames at rest above the goal, 10 cm down, release."""
    side = [(20 - 0.5 * k, 0.0, 30.0) for k in range(41)]
    down = [(0.0, 0.0, 30.0 - 0.5 * k) for k in range(1, 21)]
    path = np.array(side + [side[-1]] * wait + down)
    ahead = np.vstack([path[1:], path[-1:]])
    grip = np.r_[-np.ones(len(path)), 1.0]
    return np.vstack([path, path[-1:]]), np.vstack([ahead, path[-1:]]), grip


def report(monkeypatch, tmp_path, wait):
    parts = [episode(wait) for _ in range(3)]
    a = np.zeros((sum(len(p[2]) for p in parts), 8)); q = a[:, :7].copy()
    q[:, :3], a[:, :3], a[:, 7] = np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
    monkeypatch.setattr(carry_lead, "load", lambda root: (q, a, np.repeat(np.arange(3), len(parts[0][2]))))
    monkeypatch.setattr(carry_lead, "hand", lambda joints: joints[:, :3])
    return carry_lead.report(tmp_path)


def test_wait_above_the_goal_is_found(monkeypatch, tmp_path):
    waits, moves = report(monkeypatch, tmp_path, 30), report(monkeypatch, tmp_path, 0)
    assert waits["frames_at_rest"]["p50"] == 30 and moves["frames_at_rest"]["p50"] == 0
    assert waits["bins"][0]["lead_cm_median"] == 0 and moves["bins"][0]["lead_cm_median"] == 0.5
    assert waits["bins"][-1] == moves["bins"][-1] and waits["episodes_released_low"] == 0
