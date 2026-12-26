"""The wrapped policy class of rollout_traced.py gives the actions of the official one, and passes on the instruction."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "cp"))
pytest.importorskip("lerobot")
from lerobot.async_inference.helpers import raw_observation_to_observation  # noqa: E402
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402
from rollout_policy_wrapper import ENV_STATE, TABLE, wrap  # noqa: E402

H, W, N = 96, 128, 3
JOINTS = [f"joint{i}" for i in range(9)]


def official_module():
    """LeRobotSyncPolicy and its helpers, taken from scripts/rollout.py, whose other imports need the simulator."""
    tree = ast.parse((ROOT / "scripts" / "rollout.py").read_text())
    keep = {"LeRobotSyncPolicy", "_patch_lerobot_config", "_LEROBOT_INCOMPAT_CONFIG_FIELDS", "_shape_summary", "_print_mapping_shapes"}
    named = {n.target.id if isinstance(n, ast.AnnAssign) else getattr(n, "name", None): n for n in tree.body}
    body = [n for name, n in named.items() if name in keep]
    assert len(body) == len(keep)
    import json
    import os
    from pathlib import Path as P

    space = dict(np=np, torch=torch, Any=Any, json=json, _json=json, os=os, _Path=P, Path=P, FRANKA_JOINT_NAMES=JOINTS,
                 get_policy_class=get_policy_class, make_pre_post_processors=make_pre_post_processors,
                 raw_observation_to_observation=raw_observation_to_observation)
    exec(compile(ast.Module(body=body, type_ignores=[]), "rollout.py", "exec"), space)
    return SimpleNamespace(space=space)


class Module:
    """Attribute access to the namespace that the official functions read their globals from."""

    def __init__(self, space):
        object.__setattr__(self, "space", space)

    def __getattr__(self, name):
        return self.space[name]

    def __setattr__(self, name, value):
        self.space[name] = value


def checkpoint(path: Path, kind: str, n_obs: int = 1, text_dim: int = 0) -> Path:
    torch.manual_seed(0)
    features = {"observation.state": PolicyFeature(FeatureType.STATE, (9,)),
                "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, H, W)),
                "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, H, W))}
    if text_dim:
        features[ENV_STATE] = PolicyFeature(FeatureType.ENV, (text_dim,))
    out = {"action": PolicyFeature(FeatureType.ACTION, (8,))}
    if kind == "act":
        cfg = ACTConfig(input_features=features, output_features=out, chunk_size=12, n_action_steps=5, dim_model=32, n_heads=2,
                        dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4, pretrained_backbone_weights=None, device="cpu")
    else:
        cfg = DiffusionConfig(input_features=features, output_features=out, n_obs_steps=n_obs, horizon=8, n_action_steps=4,
                              drop_n_last_frames=8 - 4 - n_obs + 1, down_dims=(16, 32), diffusion_step_embed_dim=16, crop_shape=(80, 112),
                              noise_scheduler_type="DDIM", num_inference_steps=2, device="cpu")
    policy = get_policy_class(kind)(cfg)
    policy.save_pretrained(path)
    stats = {k: {"min": -torch.ones(f.shape), "max": torch.ones(f.shape), "mean": torch.zeros(f.shape), "std": torch.ones(f.shape)}
             for k, f in ({k: f for k, f in features.items() if f.type is not FeatureType.VISUAL} | out).items()}
    stats |= {k: {s: v * torch.ones(3, 1, 1) for s, v in (("min", 0.0), ("max", 1.0), ("mean", 0.5), ("std", 0.25))}
              for k, f in features.items() if f.type is FeatureType.VISUAL}
    for p in make_pre_post_processors(cfg, dataset_stats=stats):
        p.save_pretrained(path)
    return path


def run(module, path: Path, kind: str, steps: int, texts: list[str]) -> torch.Tensor:
    policy = module.LeRobotSyncPolicy(kind, str(path), {"front": (H, W), "wrist": (H, W)}, None, "cpu")
    torch.manual_seed(1)
    rng = np.random.default_rng(2)
    out = []
    for _ in range(steps):
        obs = {"joint_pos": torch.from_numpy(rng.normal(size=(N, 9)).astype(np.float32)), "task_description": texts}
        obs |= {c: torch.from_numpy(rng.integers(0, 256, size=(N, H, W, 3), dtype=np.uint8)) for c in ("front", "wrist")}
        out.append(policy.get_action(obs))
    return torch.stack(out)


@pytest.mark.parametrize("kind,n_obs", [("diffusion", 1), ("diffusion", 2), ("act", 1)])
def test_same_actions(tmp_path, kind, n_obs):
    path = checkpoint(tmp_path / "c", kind, n_obs)
    official, wrapped = Module(official_module().space), Module(official_module().space)
    wrap(wrapped)
    a, b = (run(m, path, kind, 11, ["x"] * N) for m in (official, wrapped))
    assert a.shape == (11, N, 8) and torch.equal(a, b)


@pytest.mark.parametrize("batched", [True, False])
def test_batched_path_is_used_and_equal(tmp_path, monkeypatch, batched):
    """Both ways give the official actions; the batched one never calls the per-environment preparation."""
    import rollout_policy_wrapper

    monkeypatch.setattr(rollout_policy_wrapper, "BATCHED", batched)
    path = checkpoint(tmp_path / "c", "diffusion", 1)
    official, wrapped = Module(official_module().space), Module(official_module().space)
    calls = []
    prepare = wrapped.LeRobotSyncPolicy._prepare_observation
    monkeypatch.setattr(wrapped.LeRobotSyncPolicy, "_prepare_observation", lambda self, raw: calls.append(1) or prepare(self, raw))
    wrap(wrapped)
    a, b = (run(m, path, "diffusion", 9, ["x"] * N) for m in (official, wrapped))
    assert torch.equal(a, b) and len(calls) == (0 if batched else 3 * N)


def test_instruction_embedding(tmp_path):
    path = checkpoint(tmp_path / "c", "diffusion", 1, text_dim=6)
    rng = np.random.default_rng(3)
    np.savez(path / TABLE, texts=np.array(["pick a", "pick b"]), vectors=rng.normal(size=(2, 6)).astype(np.float32))
    results = {}
    for texts in (("pick a",) * 3, ("pick b",) * 3, ("pick a", "pick b", "pick a")):
        module = Module(official_module().space)
        wrap(module)
        results[texts] = run(module, path, "diffusion", 5, list(texts))
    a, b, mixed = results.values()
    assert not torch.equal(a, b)  # the instruction changes the action
    assert torch.allclose(mixed[:, [0, 2]], a[:, [0, 2]], atol=1e-5) and torch.allclose(mixed[:, 1], b[:, 1], atol=1e-5)  # each env its own
