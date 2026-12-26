import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from compare_paired import compare, outcomes  # noqa: E402


def log(path, results, shift=0.0):
    with path.open("w") as f:
        f.write(json.dumps({"type": "header"}) + "\n")
        for i, ok in results:
            f.write(json.dumps({"type": "episode", "episode": i, "status": "succeeded" if ok else "failed", "instruction": "x",
                                "factors": {"object_position": {"fork": [i / 100 + shift, 0, 0]}, "lighting": {"rect_light": [3000, 4000]}}}) + "\n")
    return path


def test_matches_by_start_and_counts_discordant_pairs(tmp_path):
    a = outcomes(log(tmp_path / "a", [(i, True) for i in range(10)]))
    b = outcomes(log(tmp_path / "b", [(i, i >= 6) for i in reversed(range(10))]))
    c = compare(a, b)
    assert (c["a"], c["b"], c["only_a"], c["only_b"]) == (10, 4, 6, 0)
    assert c["p"] == pytest.approx(2 / 2**6)


def test_refuses_different_starts(tmp_path):
    a = outcomes(log(tmp_path / "a", [(i, True) for i in range(4)]))
    b = outcomes(log(tmp_path / "b", [(i, True) for i in range(4)], shift=0.002))
    with pytest.raises(ValueError, match="not a paired"):
        compare(a, b)
