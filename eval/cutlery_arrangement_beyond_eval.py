"""The public cutlery evaluation with start areas that reach beyond our data's coverage.

Everything but the start positions is the public evaluation (cutlery_arrangement_eval.py: scene, success term, episode
length, light, task text). The public start areas lie inside the area our data covers, so its rollouts cannot tell how a
policy does outside of it; here both pieces start up to 3 cm outside the required area of
my_specs/cutlery_arrangement/object_pose.ttl. Our own analysis only, not a graded configuration.
"""

import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutlery_arrangement_eval import CutleryArrangementEnvCfg  # noqa: E402
from simulator.utils.collection_profile import apply_profile, load_profile  # noqa: E402

PROFILE = Path(__file__).resolve().parents[1] / "profiles" / "cutlery_arrangement" / "eval_beyond.json"


@configclass
class CutleryArrangementBeyondEnvCfg(CutleryArrangementEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        apply_profile(self, load_profile(PROFILE))


TASK_ID = "Beyond-CutleryArrangement-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CutleryArrangementBeyondEnvCfg"},
)
