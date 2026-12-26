"""The public cutlery evaluation, but an episode succeeds only when both pieces have been put down.

The public success term reads the horizontal positions alone, so an episode ends as soon as the second piece is carried
over its square, still in the gripper. Whether the policy then lays it down is not seen. Here, in addition, both pieces
lie on the table (root at most 1.5 cm above its height at rest there), are at rest (below 2 cm/s) and the gripper is open.
Everything else is the public evaluation. Our own analysis only, not a graded configuration. The limits were fixed on
24 December before the first run.
"""

import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutlery_arrangement_eval import CutleryArrangementEnvCfg, TerminationsCfg, cutlery_arranged  # noqa: E402

REST_HEIGHT = {"fork": 0.705, "knife": 0.7125}  # world z of the root when the piece lies flat on the table
MAX_ABOVE, MAX_SPEED, MIN_OPENING = 0.015, 0.02, 0.06  # m, m/s, m (sum of both fingers; 0.08 = fully open)


def cutlery_put_down(env, plate_cfg, fork_cfg, knife_cfg, side_offset: float, half_size: float) -> torch.Tensor:
    ok = cutlery_arranged(env, plate_cfg, fork_cfg, knife_cfg, side_offset, half_size)
    for name, height in REST_HEIGHT.items():
        d = env.scene[name].data
        ok &= (d.root_pos_w[:, 2] <= height + MAX_ABOVE) & (d.root_lin_vel_w.norm(dim=1) < MAX_SPEED)
    robot = env.scene["robot"]
    fingers = [i for i, n in enumerate(robot.joint_names) if "finger" in n]
    return ok & (robot.data.joint_pos[:, fingers].sum(dim=1) > MIN_OPENING)


@configclass
class PutDownTerminationsCfg(TerminationsCfg):
    success = DoneTerm(func=cutlery_put_down, params=TerminationsCfg().success.params)


@configclass
class CutleryArrangementPutDownEnvCfg(CutleryArrangementEnvCfg):
    terminations: PutDownTerminationsCfg = PutDownTerminationsCfg()


TASK_ID = "PutDown-CutleryArrangement-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CutleryArrangementPutDownEnvCfg"},
)
