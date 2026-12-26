"""Resumable recording (scripts/cp/segmented_dataset.py): a killed run loses at most its open round."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from segmented_dataset import SegmentedDataset  # noqa: E402

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
    "action": {"dtype": "float32", "shape": (2,), "names": None},
}
FP = {"task": "t", "seed": 0}


def _episode(value: float, length: int = 5) -> list[dict]:
    return [{"observation.state": np.full(2, value, np.float32), "action": np.full(2, value, np.float32), "task": "do it"}
            for _ in range(length)]


def _make(root: Path, fingerprint: dict = FP, fresh: bool = False) -> SegmentedDataset:
    return SegmentedDataset(root, "local/test", FEATURES, fingerprint, fresh=fresh, fps=60, robot_type="x",
                            use_videos=False)


def test_kill_and_resume(tmp_path: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "local" / "rec"
    seg = _make(root)
    assert seg.start_seed(5) == 5 and not seg.resumed
    for v in (1, 2, 3):
        seg.save_episode(_episode(v))
    seg.commit(attempts=4, saved=3)
    seg.commit(attempts=8, saved=3)  # a round without a successful episode
    seg.save_episode(_episode(9))  # round in progress when the process is killed: never committed
    del seg
    gc.collect()

    seg = _make(root)
    assert seg.resumed and seg.start_seed(5) == 1005
    assert seg.counters == {"attempts": 8, "saved": 3}
    assert sorted(p.name for p in seg.parts.glob("seg-*")) == ["seg-000"]  # the uncommitted segment is gone
    for v in (4, 5):
        seg.save_episode(_episode(v, length=3))
    seg.commit(attempts=12, saved=5)
    assert seg.finish() == 5
    assert not seg.parts.exists()

    ds = LeRobotDataset("local/test", root=root)
    assert ds.num_episodes == 5 and ds.num_frames == 3 * 5 + 2 * 3
    values = sorted({float(ds[i]["action"][0]) for i in range(ds.num_frames)})
    assert values == [1.0, 2.0, 3.0, 4.0, 5.0]  # the killed round's episode (9) is not in the dataset


def test_other_settings_refused(tmp_path: Path) -> None:
    root = tmp_path / "local" / "rec"
    seg = _make(root)
    seg.start_seed(0)
    seg.save_episode(_episode(1))
    seg.commit(attempts=1, saved=1)
    with pytest.raises(SystemExit):
        _make(root, fingerprint={"task": "other", "seed": 0})
    fresh = _make(root, fingerprint={"task": "other", "seed": 0}, fresh=True)
    assert fresh.counters == {} and not fresh.resumed


def test_progress_file_is_valid_json_after_each_commit(tmp_path: Path) -> None:
    root = tmp_path / "local" / "rec"
    seg = _make(root)
    seg.start_seed(0)
    for k in range(3):
        seg.save_episode(_episode(k))
        seg.commit(attempts=k + 1, saved=k + 1)
        prog = json.loads(seg.progress_path.read_text())
        assert len(prog["segments"]) == k + 1 and prog["counters"]["saved"] == k + 1
