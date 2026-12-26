"""The environment state is scaled like the joints; quiet entries and the sentence embedding are not blown up."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from norm_env import KEY, normalize_environment_state  # noqa: E402


def _config():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    return DiffusionConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,)), KEY: PolicyFeature(FeatureType.ENV, (4,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))}, device="cpu", push_to_hub=False)


def _stats():
    joints = {"min": np.array([-1.0, 0.0], np.float32), "max": np.array([1.0, 2.0], np.float32)}
    # a position over 0.4 m, a quiet entry (1 mm), two text entries
    env = {"min": np.array([0.2, 0.999, -0.03, -0.01], np.float32), "max": np.array([0.6, 1.0, 0.02, 0.05], np.float32)}
    return {"observation.state": joints, "action": dict(joints), KEY: env}


def test_scaling_reaches_the_processor_and_the_saved_checkpoint(tmp_path):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cfg, stats = _config(), _stats()
    scaled = normalize_environment_state(cfg, stats, ["piece.x", "piece.cos_yaw", "text_0", "text_1"], floor=0.05)
    assert stats[KEY]["min"][0] == np.float32(0.2)  # the dataset's own statistics are not touched
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=scaled)
    batch = {"observation.state": torch.tensor([[0.0, 1.0]]), KEY: torch.tensor([[0.6, 1.0, 0.02, 0.05]]), "action": torch.zeros(1, 2)}
    out = pre(dict(batch))[KEY][0]
    assert torch.allclose(out, torch.tensor([1.0, 0.01, 0.02, 0.05]), atol=1e-4)
    # the rollout scripts load the processors from the checkpoint
    cfg.save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    again, _ = make_pre_post_processors(policy_cfg=PreTrainedConfig.from_pretrained(tmp_path), pretrained_path=str(tmp_path))
    assert torch.allclose(again(dict(batch))[KEY][0], out)


def test_without_an_environment_state_nothing_changes():
    cfg, stats = _config(), _stats()
    stats.pop(KEY)
    before = dict(cfg.normalization_mapping)
    assert normalize_environment_state(cfg, stats) is stats and cfg.normalization_mapping == before
