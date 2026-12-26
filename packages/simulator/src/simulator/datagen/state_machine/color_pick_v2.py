"""State machine for the instructed pick (HCIS-ToyColorPick-SingleArm-v0): put only the named block into the box.

The toy blocks v2 machine (pick_place_v2.py) restricted to one object per episode: each environment starts at its
episode's target (``env.target_object_index``, drawn by the task at reset) and is done after that block's retreat.
With ``max_retries`` > 0 a missed grasp or a block that did not end in the box is picked again, as in the cutlery
machine v4; only the target is ever handled. The grasp geometry per block is the toy task's. Success is the task's
term: the target inside the box, the other blocks outside.
"""

from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply

from .pick_place_v2 import (
    DONE,
    RELEASE,
    ToyBlocksCollectionStateMachineV2,
    ToyBlocksCollectionStateMachineV5,
    ToyBlocksCollectionStateMachineV6,
)


class ToyColorPickStateMachineV2(ToyBlocksCollectionStateMachineV2):
    MAX_ROUND_STEPS = 1700  # 28.3 s, below the 30 s episode of the task
    retry_min_steps = 750  # one pick and place of this machine

    def _targets(self, env) -> torch.Tensor:
        target = getattr(env, "target_object_index", None)
        if target is None:
            raise RuntimeError("the environment has no target_object_index (use HCIS-ToyColorPick-SingleArm-v0)")
        return target.to(self._obj.device)

    def _start_targets(self, env, ids=None) -> None:
        target = self._targets(env)
        if ids is None:
            ids = torch.arange(len(target), device=self._obj.device)
        self._obj[ids] = target[ids].long()
        self._attempted[ids] = True  # the other blocks are never picked

    def reset_envs(self, env, env_ids) -> None:
        super().reset_envs(env, env_ids)
        self._start_targets(env, torch.as_tensor(env_ids, dtype=torch.long, device=self._obj.device))

    def get_action(self, env) -> torch.Tensor:
        if self._round_steps == 0:
            self._start_targets(env)
        return super().get_action(env)

    def advance(self) -> None:
        if self.max_retries > 0:  # the retry logic only finds the target (every other block counts as done)
            super().advance()
            return
        before = self._obj.clone()
        super().advance()
        moved_on = self._obj != before  # the base machine would continue with the next block
        self._obj = torch.where(moved_on, before, self._obj)
        self._phase = torch.where(moved_on, torch.full_like(self._phase, DONE), self._phase)
        self._episode_done = self.is_episode_done

    def _is_target(self, env) -> torch.Tensor:
        return torch.nn.functional.one_hot(self._targets(env).long(), len(self.OBJECTS)).bool()

    def _object_goals(self, env):
        inside, reach = super()._object_goals(env)
        return inside | ~self._is_target(env), reach

    def success_mask(self, env) -> torch.Tensor:
        return (self._in_box(env) == self._is_target(env)).all(dim=1)


class ToyColorPickStateMachineV4(ToyColorPickStateMachineV2):
    """v2 with recovery (only the target block is ever retried)."""

    max_retries = 2


class ToyColorPickStateMachineV5(ToyColorPickStateMachineV2, ToyBlocksCollectionStateMachineV5):
    """v4 with the damped, settled grasp of the block machine v5 (only the target block is ever handled). The single
    block is put in the middle of the box, as far from every wall as possible."""

    max_retries = 2
    BOX_MIDDLE = (0.0015, -0.0045)  # m from the box's root in world axes (storage_box.usd)
    _middle: torch.Tensor | None = None  # the held block's middle relative to its root, in world axes

    def _place_point(self, env):
        place = env.scene[self.m._STORAGE_BOX_NAME].data.root_pos_w.clone()
        middle = quat_apply(self._gather(env, "root_quat_w"), self._per_obj([self.MIDDLE[o] for o in self.OBJECTS], env))
        if self._middle is None:
            self._middle = middle.clone()
        holding = self._phase < RELEASE  # a released block may roll; the hand's way back does not follow it
        self._middle[holding] = middle[holding]
        place[:, :2] += torch.tensor(self.BOX_MIDDLE, device=place.device) - self._middle[:, :2]  # the point is the block's root
        return place


class ToyColorPickStateMachineV6(ToyColorPickStateMachineV5, ToyBlocksCollectionStateMachineV6):
    """v5 with the descent of the block machine v6."""
