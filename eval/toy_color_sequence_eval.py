"""Public evaluation of the advanced task HCIS-ToyColorSequence-SingleArm-v0: two named blocks into the box, in the stated order.

Layout, lighting and wording as in eval/toy_color_pick_eval.py and eval/toy_blocks_collection_eval.py; the ordered pair is drawn
uniformly from the six per episode. Success: both blocks in the box in the stated order, the third outside, released and at rest
for one second. Episode length 60 s. Use with scripts/rollout.py or scripts/cp/rollout_lowdim.py --task.
"""

import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_color_pick_eval import PUBLIC_LAYOUT  # noqa: E402  (also sets the seed of the public evaluations)

from simulator.tasks.toy_color_sequence.toy_color_sequence_env_cfg import PAIRS, ToyColorSequenceEnvCfg  # noqa: E402
from simulator.utils.collection_profile import apply_profile  # noqa: E402


@configclass
class ToyColorSequenceEvalEnvCfg(ToyColorSequenceEnvCfg):
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    pair_weights: dict[str, float] = {pair: 1.0 / 6.0 for pair in PAIRS}

    def __post_init__(self) -> None:
        super().__post_init__()
        apply_profile(self, PUBLIC_LAYOUT)


TASK_ID = "Public-ToyColorSequence-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyColorSequenceEvalEnvCfg"},
)
