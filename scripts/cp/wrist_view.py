"""Where the objects appear in the wrist image, computed from the joint positions (targets of aux_position.py).

The wrist camera is fixed to the Franka hand (tasks/template/single_arm_franka_cfg.py): 4 cm from the hand's
origin along its x axis, looking along the hand's z axis, focal length 24 with a horizontal aperture of 38.11,
640x480 pixels. With the arm's forward kinematics every recorded object position gives a point in the image.
"""

from __future__ import annotations

import math

import torch

# Modified (Craig) Denavit-Hartenberg parameters of the Franka Panda
_A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
_D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
_ALPHA = (0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2)
_FLANGE = 0.107  # hand frame: the flange turned by -45 degrees

FOCAL = 24.0 / 38.11 * 2.0  # focal length in half image widths
ASPECT = 640 / 480
CAMERA_X = 0.04  # m, camera position in the hand frame

# Robot base in the env frame (tasks/*/..._env_cfg.py); in every task it is turned by +90 degrees about z.
ROBOT_BASE = {
    "fork": (7.0, 2.4, 0.6), "knife": (7.0, 2.4, 0.6),
    "blue_cup": (9.0, 6.0, 0.9), "pink_cup": (9.0, 6.0, 0.9),
    "red_block": (3.3, 0.35, 0.28), "green_block": (3.3, 0.35, 0.28), "blue_block": (3.3, 0.35, 0.28),
}


def _link(a: float, d: float, alpha: float, theta: torch.Tensor) -> torch.Tensor:
    ct, st = torch.cos(theta), torch.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    o, z = torch.ones_like(theta), torch.zeros_like(theta)
    rows = [(ct, -st, z, a * o), (st * ca, ct * ca, -sa * o, -d * sa * o), (st * sa, ct * sa, ca * o, d * ca * o), (z, z, z, o)]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def hand_pose(q: torch.Tensor) -> torch.Tensor:
    """(n, 4, 4) pose of ``panda_hand`` in the robot's base frame from the seven arm joints (n, >= 7), in rad."""
    pose = _link(_A[0], _D[0], _ALPHA[0], q[:, 0])
    for i in range(1, 7):
        pose = pose @ _link(_A[i], _D[i], _ALPHA[i], q[:, i])
    return pose @ _link(0.0, _FLANGE, 0.0, torch.full_like(q[:, 0], -math.pi / 4))


def wrist_image_points(q: torch.Tensor, points: torch.Tensor, base) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project env-frame ``points`` (n, k, 3) into the wrist image.

    Returns (uv, depth, visible): uv (n, k, 2) in [-1, 1] over the full image (x to the right, y down), the depth along
    the optical axis in m, and whether the point lies in front of the camera and inside the image.
    """
    d = points - torch.as_tensor(base, dtype=points.dtype, device=points.device)
    d = torch.stack([d[..., 1], -d[..., 0], d[..., 2]], dim=-1)  # base frame
    pose = hand_pose(q)
    local = (d - pose[:, None, :3, 3]) @ pose[:, :3, :3]  # hand frame
    x, y, z = local[..., 1], CAMERA_X - local[..., 0], local[..., 2]
    depth = z.clamp_min(1e-3)
    uv = torch.stack([FOCAL * x / depth, FOCAL * ASPECT * y / depth], dim=-1)
    return uv, z, (z > 0.02) & (uv.abs() < 1.0).all(dim=-1)
