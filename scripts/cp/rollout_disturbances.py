"""Two disturbances for the robustness tests of the low-dim policies (rollout_lowdim.py --push / --pos_error).

An image policy misjudges positions and leaves the demonstrated path. The low-dim policies see exact positions, so
their success rate alone does not tell whether they can come back. The tests add what cameras would add:

    Push         while the hand is above the table its target is moved by a smooth random offset: an
                 Ornstein-Uhlenbeck process (correlation time 40 steps) with a std drawn per episode from U(0, push),
                 half as large vertically, fading out between 4.0 and 1.2 cm above the grasp height. It is the
                 disturbance of the disturbed demonstrations (state machine option ``disturb``), applied to a policy.
    PositionError  every object's position is reported with an error that is constant in an episode (x, y drawn from
                 N(0, pos_error)) as long as the hand is more than 10 cm away horizontally, and exactly within 4 cm:
                 a far camera that is slightly wrong and a wrist camera that sees the piece under the hand.

Both draw from their own generators, so two policies tested with one seed get the same disturbances.
"""

from __future__ import annotations

import torch

GRASP_HAND_Z = 0.113  # hand above the table when the fingers close (cutlery demonstrator v5)


class Push:
    def __init__(self, env, hand_idx: int, std: float, seed: int, table_z: float, tau: float = 40.0):
        self.env, self.hand, self.max_std, self.keep, self.table_z = env, hand_idx, std, 1.0 - 1.0 / tau, table_z
        self.gen = torch.Generator(device=env.device).manual_seed(seed + 104729)
        self.arm = env.scene["robot"].find_joints("panda_joint.*")[0]
        self.reset()

    def _randn(self, *shape):
        return torch.randn(shape, generator=self.gen, device=self.env.device)

    def reset(self) -> None:
        n = self.env.num_envs
        self.offset = torch.zeros(n, 3, device=self.env.device)
        self.std = self.max_std * torch.rand((n, 1), generator=self.gen, device=self.env.device)

    def joint_offset(self) -> torch.Tensor:
        """(num_envs, 7) to add to the arm's joint targets in this step."""
        robot = self.env.scene["robot"]
        self.offset = self.keep * self.offset + (1.0 - self.keep**2) ** 0.5 * self.std * self._randn(self.env.num_envs, 3)
        height = robot.data.body_pos_w[:, self.hand, 2] - self.env.scene.env_origins[:, 2] - self.table_z - GRASP_HAND_Z
        gate = torch.clamp((height - 0.012) / 0.028, 0.0, 1.0).unsqueeze(1)
        move = gate * self.offset * torch.tensor([1.0, 1.0, 0.5], device=self.env.device)
        jac = robot.root_physx_view.get_jacobians()[:, self.hand - 1][:, :, self.arm]  # world axes; fixed base
        twist = torch.cat([move, torch.zeros_like(move)], dim=1).unsqueeze(-1)
        reg = 0.05**2 * torch.eye(6, device=jac.device, dtype=jac.dtype)
        return (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + reg, twist)).squeeze(-1)


class PositionError:
    NEAR, FAR = 0.04, 0.10  # m, horizontal distance between the hand and the object

    def __init__(self, env, hand_idx: int, objects: list[str], std: float, seed: int):
        self.env, self.hand, self.objects, self.std = env, hand_idx, objects, std
        self.gen = torch.Generator(device=env.device).manual_seed(seed + 15485863)
        self.reset()

    def reset(self) -> None:
        shape = (self.env.num_envs, len(self.objects), 3)
        self.error = self.std * torch.randn(shape, generator=self.gen, device=self.env.device)
        self.error[..., 2] = 0.0

    def now(self) -> torch.Tensor:
        """(num_envs, objects, 3) error of the reported positions in this step."""
        hand = self.env.scene["robot"].data.body_pos_w[:, self.hand, :2]
        dist = torch.stack([torch.linalg.norm(self.env.scene[o].data.root_pos_w[:, :2] - hand, dim=1) for o in self.objects], dim=1)
        return torch.clamp((dist - self.NEAR) / (self.FAR - self.NEAR), 0.0, 1.0).unsqueeze(-1) * self.error
