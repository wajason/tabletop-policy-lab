"""Loading a trained low-dim policy and the input format of its training data (rollout_lowdim.py, record_dagger.py).

Kept apart from the scripts, which start the simulator when imported. The input format (frame of the
object positions, hand features, text embedding) is read from the training dataset's meta/collection.json
through the checkpoint's train_config.json, so evaluation builds the same observation as recording did.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path


def training_records(ckpt: str) -> list[dict]:
    """meta/collection.json records of the dataset the checkpoint was trained on ([] if unknown)."""
    try:
        root = json.loads((Path(ckpt) / "train_config.json").read_text())["dataset"]["root"]
        collection = Path(root) / "meta" / "collection.json"
        records = json.loads(collection.read_text()) if collection.exists() else []
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return []
    return [r for r in (records if isinstance(records, list) else [records]) if isinstance(r, dict)]


def training_env_frame(ckpt: str) -> str:
    """env_frame of the training dataset (last record naming one), default world."""
    frames = [r["env_frame"] for r in training_records(ckpt) if "env_frame" in r]
    return frames[-1] if frames else "world"


def training_ee_features(ckpt: str) -> int:
    """Whether the training dataset's environment state includes the hand features (lowdim_obs.py)."""
    found = [int(r["ee_features"]) for r in training_records(ckpt) if "ee_features" in r]
    if found and len(set(found)) > 1:
        raise ValueError(f"{ckpt}: training dataset mixes recordings with and without ee_features")
    return found[-1] if found else 0


def training_text_embedding(ckpt: str) -> dict | None:
    """Text encoder appended to observation.environment_state in training (add_text_embedding.py), or None."""
    found = [r["text_embedding"] for r in training_records(ckpt) if "text_embedding" in r]
    return found[-1] if found else None


def load_policy(policy_type: str, ckpt: str, device: str, ddim_steps: int | None = None, n_action_steps: int | None = None):
    """(policy, preprocessor, postprocessor) as scripts/rollout.py builds them; optional DDIM sampler and action steps."""
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    policy = get_policy_class(policy_type.removeprefix("lerobot-")).from_pretrained(ckpt, local_files_only=True)
    policy.to(device)
    policy.eval()
    if ddim_steps is not None:
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler

        old = policy.diffusion.noise_scheduler
        params = inspect.signature(DDIMScheduler.__init__).parameters
        policy.diffusion.noise_scheduler = DDIMScheduler(**{k: v for k, v in old.config.items() if k in params})
        policy.diffusion.num_inference_steps = ddim_steps
    if n_action_steps is not None:
        policy.config.n_action_steps = n_action_steps
        policy.reset()
    dev = {"device": device}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": dev,
                                                                 "rename_observations_processor": {"rename_map": {}}},
                                         postprocessor_overrides={"device_processor": dev})
    return policy, pre, post
