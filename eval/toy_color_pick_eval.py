"""Public evaluation of the instructed pick (HCIS-ToyColorPick-SingleArm-v0): only the named block into the box.

Same layout, lighting and reference forms as eval/toy_blocks_collection_eval.py (blocks within 3 cm of
their public positions, intensity 2500-8000, 3000-6500 K, name and colour forms equally often); the
target block is drawn uniformly per episode. Success: the target inside the box, the others outside.
Episode length 30 s (one block). Use with scripts/rollout.py or scripts/cp/rollout_lowdim.py --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.toy_color_pick.toy_color_pick_env_cfg import BLOCK_NAMES, ToyColorPickEnvCfg
from simulator.utils.collection_profile import apply_profile

configure_seed(42)

PUBLIC_LAYOUT = {
    "init_pos": {"green_block": [3.45, 0.82, 0.45], "blue_block": [3.33, 0.82, 0.45], "red_block": [3.39, 0.72, 0.45]},
    "pose_ranges": {name: {"x": [-0.03, 0.03], "y": [-0.03, 0.03]} for name in BLOCK_NAMES},
    "min_distance": 0.08,
    "light": {"intensity_range": [2500.0, 8000.0], "color_temperature_range": [3000.0, 6500.0]},
    "reference_weights": {"name": 0.5, "color": 0.5},
}


@configclass
class ToyColorPickEvalEnvCfg(ToyColorPickEnvCfg):
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    target_weights: dict[str, float] = {name: 1.0 / 3.0 for name in BLOCK_NAMES}

    def __post_init__(self) -> None:
        super().__post_init__()
        apply_profile(self, PUBLIC_LAYOUT)


TASK_ID = "Public-ToyColorPick-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyColorPickEvalEnvCfg"},
)
