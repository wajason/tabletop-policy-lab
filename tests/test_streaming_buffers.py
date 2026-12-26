"""Streaming episode buffers (packages/simulator/.../streaming_buffers.py): videos encoded while recording.

Checked: every saved episode has exactly one decoded video frame per dataset row, each frame shows the content
that was recorded for that row, dropped episodes leave no temporary files, and interleaved environments do not
mix.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "packages" / "simulator" / "src" / "simulator" / "utils"


def _load(name: str):
    """Import a simulator.utils module without importing the simulator package (it needs Isaac Lab)."""
    pkg = types.ModuleType("_su")
    pkg.__path__ = [str(UTILS)]
    sys.modules.setdefault("_su", pkg)
    spec = importlib.util.spec_from_file_location(f"_su.{name}", UTILS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_su.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
    "action": {"dtype": "float32", "shape": (2,), "names": None},
    "observation.images.front": {"dtype": "video", "shape": (96, 128, 3), "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (96, 128, 3), "names": ["height", "width", "channels"]},
}


def _image(env: int, t: int) -> np.ndarray:
    """A solid-colour frame whose value encodes the environment and the time (robust to h264 compression)."""
    return np.full((96, 128, 3), (30 + 40 * env, 20 + 5 * (t % 40), 200), dtype=np.uint8)


def test_streaming_buffers_keep_frames_aligned(tmp_path: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _load("episode_buffers")
    streaming = _load("streaming_buffers")
    root = tmp_path / "ds"
    ds = LeRobotDataset.create(repo_id="local/s", root=root, fps=60, features=FEATURES, robot_type="x", use_videos=True)
    buf = streaming.StreamingEpisodeBuffers(ds, encoder_threads=1)
    lengths = {0: 25, 1: 40, 2: 33}
    for t in range(40):
        for env, n in lengths.items():
            if t < n:
                img = _image(env, t)
                buf.add_frame(env, {"observation.state": np.array([env, 0], np.float32), "action": np.array([t, 0], np.float32),
                                    "observation.images.front": img, "observation.images.wrist": img[:, ::-1].copy(),
                                    "task": "t"})
    buf.discard(1)  # env 1 failed: dropped
    assert buf.save(2) and buf.save(0)  # saved in a different order than recorded
    ds.finalize()
    assert not [p for p in root.iterdir() if p.is_dir() and p.name.startswith("tmp")]

    out = LeRobotDataset("local/s", root=root)
    assert out.num_episodes == 2 and out.num_frames == 33 + 25
    for i in range(out.num_frames):
        item = out[i]
        env, t = int(item["observation.state"][0]), int(item["action"][0])
        for key in ("observation.images.front", "observation.images.wrist"):
            mean = (item[key].numpy().reshape(3, -1).mean(axis=1) * 255)
            expected = _image(env, t).reshape(-1, 3).mean(axis=0)
            assert np.abs(mean - expected).max() < 4, (i, env, t, key, mean, expected)


def test_blocking_feed_never_drops(tmp_path: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _load("episode_buffers")
    streaming = _load("streaming_buffers")
    ds = LeRobotDataset.create(repo_id="local/b", root=tmp_path / "ds", fps=60, features=FEATURES, robot_type="x",
                               use_videos=True)
    buf = streaming.StreamingEpisodeBuffers(ds, encoder_threads=1, queue_maxsize=2)  # small queue: feeding must wait
    for t in range(120):
        img = _image(0, t)
        buf.add_frame(0, {"observation.state": np.zeros(2, np.float32), "action": np.array([t, 0], np.float32),
                          "observation.images.front": img, "observation.images.wrist": img, "task": "t"})
    assert buf.save(0)
    ds.finalize()
    out = LeRobotDataset("local/b", root=tmp_path / "ds")
    assert out.num_frames == 120
    assert abs(float(out[119]["observation.images.front"][1].mean()) * 255 - (20 + 5 * (119 % 40))) < 4
