"""scripts/cp/speed_dependence.py on artificial commands (no dataset, no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from speed_dependence import explained  # noqa: E402


def test_speed_dependence_is_visible_in_the_gap() -> None:
    rng = np.random.default_rng(0)
    height, speed = rng.uniform(11.8, 13.2, 4000), rng.normal(-5, 3, 4000)
    by_position = -0.4 - 0.2 * (height - 11.2)  # the rule of demonstrator v6
    by_speed = by_position - 0.1 * speed  # a brake
    assert explained(height, speed, by_position)[0] > 0.999
    low, high = explained(height, speed, by_speed)
    assert low < 0.2 and high > 0.999
