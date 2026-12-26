"""State machine for the advanced task HCIS-ToyColorSequence-SingleArm-v0: two named blocks into the box, in the stated order.

The machine of the single pick task (color_pick_v2.py) that handles two blocks of an episode one after the other. The second
block is locked until the first lies in the box: a first block that was missed or dropped is picked again (``max_retries``)
before anything else happens, so a demonstration never shows the wrong order. Every block has its own place in the box; where a
block goes therefore depends on the held block only, not on the history. Success is the task's rule: both blocks in the box, the
third outside, the order kept.
"""

from __future__ import annotations

import torch

from .color_pick_v2 import ToyColorPickStateMachineV6
from .pick_place_v2 import ToyBlocksCollectionStateMachineV5


class ToyColorSequenceStateMachineV6(ToyColorPickStateMachineV6):
    MAX_ROUND_STEPS = 3500  # 58.3 s, below the 60 s episode of the task
    SLOT = {"green_block": -0.075, "blue_block": 0.0, "red_block": 0.075}  # m from the box's middle along its long side (world y)

    def _second(self, env) -> torch.Tensor:
        second = getattr(env, "second_object_index", None)
        if second is None:
            raise RuntimeError("the environment has no second_object_index (use HCIS-ToyColorSequence-SingleArm-v0)")
        return second.to(self._obj.device).long()

    def _start_targets(self, env, ids=None) -> None:
        from simulator.tasks.toy_color_sequence.toy_color_sequence_env_cfg import OrderTracker

        super()._start_targets(env, ids)
        if ids is None or getattr(self, "_order", None) is None:
            self._order = OrderTracker(env.num_envs, self._obj.device)
        else:
            self._order.reset(ids)

    def get_action(self, env) -> torch.Tensor:
        action = super().get_action(env)
        rows, inside = torch.arange(env.num_envs, device=self._obj.device), self._in_box(env)
        first, second = self._targets(env).long(), self._second(env)
        self._order.update(inside, first, second)
        # unlock the second block as soon as the first is in the box; it is attempted once it has become the current block
        self._attempted[rows, second] = ~self._order.first_seen | (self._obj == second)
        return action

    def _object_goals(self, env):
        inside, reach = ToyBlocksCollectionStateMachineV5._object_goals(self, env)
        rows, first, second = torch.arange(env.num_envs, device=inside.device), self._targets(env).long(), self._second(env)
        done = torch.ones_like(inside)  # the third block is never handled
        done[rows, first] = inside[rows, first]
        done[rows, second] = inside[rows, second] | ~(self._order.first_seen | inside[rows, first])
        return done, reach

    def _place_point(self, env):
        place = super()._place_point(env)
        place[:, 1] += self._per_obj([self.SLOT[o] for o in self.OBJECTS], env)
        return place

    def success_mask(self, env) -> torch.Tensor:
        return self._order.update(self._in_box(env), self._targets(env).long(), self._second(env))
