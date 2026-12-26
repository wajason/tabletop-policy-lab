"""Prepare lerobot/smolvla_base for this project's robot and cameras, so that a fine-tuned checkpoint runs in the unchanged
scripts/rollout.py.

The published weights expect three cameras called camera1 to camera3. LeRobot's --rename_map would map our names to them
during training, but the official rollout loads every checkpoint with an empty rename map, so such a checkpoint would not
find its images. The weights do not depend on the names or the number of cameras (each image is encoded by the same
network and appended to the sequence), and states and actions are padded to 32 values. It is therefore enough to write
our features into the configuration.

Usage: uv run --no-sync python scripts/cp/smolvla_base.py [--out checkpoints/smolvla_base_franka]
    then: POLICY=smolvla experiments/image/train.sh <dataset> <job>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

FEATURES = {"observation.state": {"type": "STATE", "shape": [9]},
            "observation.images.front": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]}}
ACTION = {"action": {"type": "ACTION", "shape": [8]}}


def adapt(config: dict) -> dict:
    """The base model's configuration with our inputs and outputs."""
    return {**config, "input_features": FEATURES, "output_features": ACTION, "push_to_hub": False, "repo_id": None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("checkpoints/smolvla_base_franka"))
    p.add_argument("--base", default="lerobot/smolvla_base")
    args = p.parse_args()
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(args.base, allow_patterns=["*.json", "*.safetensors"]))
    args.out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        dst = args.out / f.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if f.name == "config.json":
            dst.write_text(json.dumps(adapt(json.loads(f.read_text())), indent=4))
        else:
            os.symlink(f.resolve(), dst)
    print(f"{args.out}: {args.base} at {src.name} with {', '.join(FEATURES)} -> action (8)")


if __name__ == "__main__":
    main()
