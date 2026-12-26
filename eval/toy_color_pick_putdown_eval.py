"""The instructed pick evaluation, but an episode succeeds only when the block has been put down and stays in the box.

The success term of eval/toy_color_pick_eval.py reads positions alone, so an episode ends as soon as the named block is
below the rim, still in the gripper. Here, in addition, the gripper is open and the block is at rest (below 2 cm/s), and
all of this has to hold for one second without a break: a block that bounces or rolls out again does not count.
Everything else is the same evaluation. The limits were fixed on 26 December before the first run.
The step at which the success term of the original evaluation first held is kept for every finished episode
(``env.first_in_box``, -1 = never), so one run answers both evaluations; scripts/cp/rollout_traced.py stores it.
"""

import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_color_pick_eval import ToyColorPickEvalEnvCfg  # noqa: E402

from simulator.tasks.toy_color_pick.toy_color_pick_env_cfg import (  # noqa: E402
    BLOCK_NAMES,
    TerminationsCfg,
    only_target_in_box,
)

MAX_SPEED, MIN_OPENING, HOLD_S = 0.02, 0.06, 1.0  # m/s, m (sum of both fingers; 0.08 = fully open), s


class target_put_down(ManagerTermBase):
    """The named block alone lies in the box, released and at rest, for ``HOLD_S`` without a break."""

    def __init__(self, cfg: DoneTerm, env):
        super().__init__(cfg, env)
        self._fingers = [i for i, n in enumerate(env.scene["robot"].joint_names) if "finger" in n]
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._needed = round(HOLD_S / env.step_dt)
        self._age, self._first = torch.zeros_like(self._steps), torch.full_like(self._steps, -1)
        env.first_in_box = self._first.clone()

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._env.first_in_box[ids] = self._first[ids]
        self._steps[ids], self._age[ids], self._first[ids] = 0, 0, -1

    def __call__(self, env, storage_box_cfg: SceneEntityCfg) -> torch.Tensor:
        ok = only_target_in_box(env, storage_box_cfg)
        self._first = torch.where(ok & (self._first < 0), self._age, self._first)
        self._age += 1
        speed = torch.stack([env.scene[n].data.root_lin_vel_w.norm(dim=1) for n in BLOCK_NAMES], dim=1)
        ok &= speed.gather(1, env.target_object_index.unsqueeze(1)).squeeze(1) < MAX_SPEED
        ok &= env.scene["robot"].data.joint_pos[:, self._fingers].sum(dim=1) > MIN_OPENING
        self._steps = torch.where(ok, self._steps + 1, torch.zeros_like(self._steps))
        return self._steps >= self._needed


@configclass
class PutDownTerminationsCfg(TerminationsCfg):
    success = DoneTerm(func=target_put_down, params={"storage_box_cfg": SceneEntityCfg("storage_box")})


@configclass
class ToyColorPickPutDownEnvCfg(ToyColorPickEvalEnvCfg):
    terminations: PutDownTerminationsCfg = PutDownTerminationsCfg()


TASK_ID = "PutDown-ToyColorPick-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyColorPickPutDownEnvCfg"},
)
