"""The adapted SmolVLA configuration has the features that scripts/rollout.py provides, and keeps everything else."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from smolvla_base import adapt  # noqa: E402


def test_adapt_replaces_only_the_features() -> None:
    base = {"type": "smolvla", "input_features": {"observation.images.camera1": {}}, "output_features": {"action": {"shape": [6]}},
            "chunk_size": 50, "max_state_dim": 32, "push_to_hub": True, "repo_id": "someone/else"}
    out = adapt(base)
    assert set(out["input_features"]) == {"observation.state", "observation.images.front", "observation.images.wrist"}
    assert out["output_features"]["action"]["shape"] == [8] and out["input_features"]["observation.state"]["shape"] == [9]
    assert out["chunk_size"] == 50 and out["max_state_dim"] == 32
    assert out["push_to_hub"] is False and out["repo_id"] is None
    assert "observation.images.camera1" in base["input_features"]  # the original is not changed
