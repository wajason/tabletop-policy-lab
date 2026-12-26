"""The auxiliary heads read each camera's current features and leave the policy's checkpoint untouched."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
pytest.importorskip("lerobot")
from aux_position import FRONT, WRIST, AuxPosition  # noqa: E402
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from wrist_view import ROBOT_BASE, hand_pose, wrist_image_points  # noqa: E402

H, W, B = 64, 96, 3


def make(kind: str, steps: int = 1, separate: bool = False):
    inputs = {WRIST: PolicyFeature(FeatureType.VISUAL, (3, H, W)), FRONT: PolicyFeature(FeatureType.VISUAL, (3, H, W)),
              "observation.state": PolicyFeature(FeatureType.STATE, (9,))}
    outputs = {"action": PolicyFeature(FeatureType.ACTION, (8,))}
    if kind == "diffusion":
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        cfg = DiffusionConfig(input_features=inputs, output_features=outputs, n_obs_steps=steps, down_dims=(32, 64), device="cpu",
                              use_separate_rgb_encoder_per_camera=separate)
        policy, horizon = DiffusionPolicy(cfg), cfg.horizon
        lead = (B, steps)
    else:
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        cfg = ACTConfig(input_features=inputs, output_features=outputs, chunk_size=10, n_action_steps=10, dim_model=32, n_heads=2,
                        dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1, pretrained_backbone_weights=None, device="cpu")
        policy, horizon = ACTPolicy(cfg), cfg.chunk_size
        lead = (B,)
    g = torch.Generator().manual_seed(0)
    batch = {k: torch.rand(*lead, 3, H, W, generator=g) for k in (WRIST, FRONT)}
    batch |= {"observation.state": torch.rand(*lead, 9, generator=g), "action": torch.rand(B, horizon, 8, generator=g),
              "action_is_pad": torch.zeros(B, horizon, dtype=torch.bool)}
    return policy, batch


META = SimpleNamespace(features={"object_position.knife": {}, "object_position.fork": {}, "action": {}},
                       stats={"object_position.fork": {"mean": [7.05, 3.05, 0.7], "std": [0.05, 0.04, 1e-6]},
                              "object_position.knife": {"mean": [6.95, 3.15, 0.7], "std": [0.05, 0.05, 0.02]}})
RAW = {"object_position.fork": torch.tensor([[7.0, 3.0, 0.7]] * B), "object_position.knife": torch.tensor([[6.9, 3.2, 0.72]] * B)}
# joints of a demonstration while the hand hovers above the fork: it is in view, the knife is not
Q = torch.tensor([0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.785, 0.04, 0.04])


@pytest.mark.parametrize(("kind", "steps", "separate"), [("diffusion", 1, False), ("diffusion", 2, False), ("diffusion", 2, True), ("act", 1, False)])
def test_features_and_gradients(kind, steps, separate):
    policy, batch = make(kind, steps, separate)
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    aux = AuxPosition(policy, META, weight=0.5)
    assert set(policy.state_dict()) == set(before) and aux.keys == ["object_position.fork", "object_position.knife"]
    policy.train()
    q = Q.expand(B, 9) if kind == "act" else torch.stack([torch.zeros(B, 9)] * (steps - 1) + [Q.expand(B, 9)], dim=1)
    aux.stash(RAW | {"observation.state": q})
    assert torch.allclose(aux.targets[0], torch.tensor([7.0, 3.0, 0.7, 6.9, 3.2, 0.72]))
    loss, info = policy.forward(dict(batch))
    for camera in (FRONT, WRIST):  # the features are this camera's at the current step
        if kind == "act":
            want = policy.model.backbone(batch[camera])["feature_map"]
        else:
            enc = policy.diffusion.rgb_encoder
            want = (enc[aux.cameras.index(camera)] if separate else enc)(batch[camera][:, -1])
        aux.outputs.pop()  # the hook also saw this extra call
        assert torch.allclose(aux.features(camera), want, atol=1e-5)
    # the wrist targets come from the last observation step
    uv, _, seen = wrist_image_points(Q.expand(B, 9), torch.stack([RAW[k] for k in aux.keys], dim=1), ROBOT_BASE["fork"])
    assert torch.allclose(aux.view[0], uv) and bool(seen.any())
    loss.backward()
    assert info["aux_position"] > 0 and {k: v.shape for k, v in aux.error.items()} == {"front": (2,), "wrist": (2,)}
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.head.parameters())
    w = [p.clone() for p in aux.head.parameters()]
    aux.step()
    assert any(not torch.equal(a, b) for a, b in zip(w, aux.head.parameters()))
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items() if "num_batches" not in k)


def test_aux_loss_reaches_the_encoder_and_is_off_at_evaluation():
    policy, batch = make("diffusion")
    aux = AuxPosition(policy, META, weight=1.0)
    aux.stash(RAW | {"observation.state": Q.expand(B, 1, 9)})
    policy.train()
    policy.forward(dict(batch))
    aux.loss().backward()
    assert policy.diffusion.rgb_encoder.backbone[0].weight.grad.abs().sum() > 0
    policy.eval()
    _, info = policy.forward(dict(batch))
    assert not info


def test_wrist_view_geometry():
    pose = hand_pose(Q.double()[None])[0]
    base = torch.tensor(ROBOT_BASE["fork"], dtype=torch.float64)
    turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)  # base frame -> env axes

    def env(local):
        return (base + turn @ (pose[:3, :3] @ torch.tensor(local, dtype=torch.float64) + pose[:3, 3]))[None, None]

    # a point on the optical axis, 30 cm in front of the camera, appears in the centre of the image
    uv, depth, seen = wrist_image_points(Q.double()[None], env([0.04, 0.0, 0.30]), ROBOT_BASE["fork"])
    assert torch.allclose(uv, torch.zeros_like(uv), atol=1e-9) and abs(float(depth) - 0.30) < 1e-9 and bool(seen)
    # 5 cm along the hand's y axis is to the right: 24 / 38.11 * 640 * 5 / 30 = 67.2 pixels
    uv, _, _ = wrist_image_points(Q.double()[None], env([0.04, 0.05, 0.30]), ROBOT_BASE["fork"])
    assert abs(float(uv[0, 0, 0]) * 320 - 67.17) < 0.01 and abs(float(uv[0, 0, 1])) < 1e-9
    # 5 cm against the hand's x axis is down
    uv, _, _ = wrist_image_points(Q.double()[None], env([-0.01, 0.0, 0.30]), ROBOT_BASE["fork"])
    assert abs(float(uv[0, 0, 1]) * 240 - 67.17) < 0.01
    # behind the camera or outside the image: not seen
    assert not bool(wrist_image_points(Q.double()[None], env([0.04, 0.0, -0.1]), ROBOT_BASE["fork"])[2])
    assert not bool(wrist_image_points(Q.double()[None], env([0.04, 0.4, 0.3]), ROBOT_BASE["fork"])[2])
