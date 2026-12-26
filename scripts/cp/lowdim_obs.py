"""observation.environment_state of the low-dim track, built the same way in recording and in evaluation.

    objects only (default)      the K tracked objects' positions                               3K
    + ee_features 1             + the hand position and each object's position relative to it  3K + 3 + 3K
    + ee_features 2             + each object's yaw as (sin, cos)                              3K + 3 + 3K + 2K

Positions are in the env frame (world axes) or relative to the robot base (env_frame "robot"); the
object-relative-to-hand part does not depend on the frame. The hand is the Franka ``panda_hand`` body.
With ee_features the policy does not have to learn the arm's forward kinematics to know where the hand
is relative to the object (robomimic's low-dim observations include the same quantities; the image
policies see it in the wrist camera).
"""

from __future__ import annotations

import torch

HAND_BODY = "panda_hand"


def hand_index(robot) -> int:
    ids, _ = robot.find_bodies(HAND_BODY)
    if len(ids) != 1:
        raise ValueError(f"expected one '{HAND_BODY}' body, found {ids}")
    return int(ids[0])


def _yaw(q: torch.Tensor) -> torch.Tensor:
    """Heading of a (w, x, y, z) quaternion batch."""
    w, x, y, z = q.unbind(dim=1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def env_state(env, objects: list[str], env_frame: str = "world", ee_features: int = 0, hand_idx: int | None = None,
              pos_error: torch.Tensor | None = None) -> torch.Tensor:
    """``pos_error``: (num_envs, objects, 3), added to the objects' positions (robustness tests of rollout_lowdim.py)."""
    robot = env.scene["robot"]
    ref = robot.data.root_pos_w if env_frame == "robot" else env.scene.env_origins
    pos = [env.scene[o].data.root_pos_w for o in objects]
    if pos_error is not None:
        pos = [p + pos_error[:, i] for i, p in enumerate(pos)]
    parts = [p - ref for p in pos]
    if ee_features:
        hand = robot.data.body_pos_w[:, hand_index(robot) if hand_idx is None else hand_idx]
        parts += [hand - ref] + [p - hand for p in pos]
    if int(ee_features) >= 2:  # pieces that were pushed can lie turned: the grasp needs their heading
        yaws = [_yaw(env.scene[o].data.root_quat_w) for o in objects]
        parts += [torch.stack([torch.sin(y), torch.cos(y)], dim=1) for y in yaws]
    return torch.cat(parts, dim=1)


def env_state_names(objects: list[str], ee_features: int = 0) -> list[str]:
    names = [f"{o}.{a}" for o in objects for a in "xyz"]
    if ee_features:
        names += [f"hand.{a}" for a in "xyz"] + [f"{o}_minus_hand.{a}" for o in objects for a in "xyz"]
    if int(ee_features) >= 2:
        names += [f"{o}.{a}_yaw" for o in objects for a in ("sin", "cos")]
    return names
