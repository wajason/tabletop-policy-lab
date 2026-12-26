"""State machine variants per task, used by the recording and probe scripts of this fork.

    v1  the original state machines (fixed phase durations)
    v2  convergence-gated phases, rollout gains, latched targets, evaluation success term (pick_place_v2.py,
        cup_stacking_v2.py, color_pick_v2.py)
    v3  cutlery only: v2 plus the placement and far-reach fixes (CutleryArrangementStateMachineV3)
    v4  v3 (cutlery) or v2 (toy blocks, colour pick) plus recovery: missed grasps and pieces that did not reach
        their goal are picked again
    v5  v4 plus a damped approach that settles before the gripper closes (cutlery, toy blocks, colour pick)
    v6  v5 with a descent whose commands depend on the position only, so that a policy can imitate it (cutlery, toy
        blocks, colour pick)
"""

from __future__ import annotations

VARIANTS = ("v1", "v2", "v3", "v4", "v5", "v6")


def state_machine_class(task: str, variant: str):
    """The state machine class of ``task`` (gym id) for ``variant``; raises ValueError if there is none."""
    if variant == "v1":
        from .cup_stacking import CupStackingStateMachine
        from .cutlery_arrangement import CutleryArrangementStateMachine
        from .toy_blocks_collection import ToyBlocksCollectionStateMachine

        table = {
            "HCIS-CupStacking-SingleArm-v0": CupStackingStateMachine,
            "HCIS-CutleryArrangement-SingleArm-v0": CutleryArrangementStateMachine,
            "HCIS-ToyBlocksCollection-SingleArm-v0": ToyBlocksCollectionStateMachine,
        }
    elif variant == "v2":
        from .color_pick_v2 import ToyColorPickStateMachineV2
        from .cup_stacking_v2 import CupStackingStateMachineV2
        from .pick_place_v2 import CutleryArrangementStateMachineV2, ToyBlocksCollectionStateMachineV2

        table = {
            "HCIS-CupStacking-SingleArm-v0": CupStackingStateMachineV2,
            "HCIS-CutleryArrangement-SingleArm-v0": CutleryArrangementStateMachineV2,
            "HCIS-ToyBlocksCollection-SingleArm-v0": ToyBlocksCollectionStateMachineV2,
            "HCIS-ToyColorPick-SingleArm-v0": ToyColorPickStateMachineV2,
        }
    elif variant in ("v3", "v4"):
        from .pick_place_v2 import CutleryArrangementStateMachineV3, CutleryArrangementStateMachineV4

        cls = CutleryArrangementStateMachineV3 if variant == "v3" else CutleryArrangementStateMachineV4
        table = {"HCIS-CutleryArrangement-SingleArm-v0": cls}
        if variant == "v4":
            from .color_pick_v2 import ToyColorPickStateMachineV4
            from .pick_place_v2 import ToyBlocksCollectionStateMachineV4

            table["HCIS-ToyBlocksCollection-SingleArm-v0"] = ToyBlocksCollectionStateMachineV4
            table["HCIS-ToyColorPick-SingleArm-v0"] = ToyColorPickStateMachineV4
    elif variant == "v5":
        from .color_pick_v2 import ToyColorPickStateMachineV5
        from .pick_place_v2 import CutleryArrangementStateMachineV5, ToyBlocksCollectionStateMachineV5

        table = {
            "HCIS-CutleryArrangement-SingleArm-v0": CutleryArrangementStateMachineV5,
            "HCIS-ToyBlocksCollection-SingleArm-v0": ToyBlocksCollectionStateMachineV5,
            "HCIS-ToyColorPick-SingleArm-v0": ToyColorPickStateMachineV5,
        }
    elif variant == "v6":
        from .color_pick_v2 import ToyColorPickStateMachineV6
        from .color_sequence_v2 import ToyColorSequenceStateMachineV6
        from .pick_place_v2 import CutleryArrangementStateMachineV6, ToyBlocksCollectionStateMachineV6

        table = {
            "HCIS-CutleryArrangement-SingleArm-v0": CutleryArrangementStateMachineV6,
            "HCIS-ToyBlocksCollection-SingleArm-v0": ToyBlocksCollectionStateMachineV6,
            "HCIS-ToyColorPick-SingleArm-v0": ToyColorPickStateMachineV6,
            "HCIS-ToyColorSequence-SingleArm-v0": ToyColorSequenceStateMachineV6,
        }
    else:
        raise ValueError(f"unknown state machine variant {variant!r}; one of {VARIANTS}")
    if task not in table:
        raise ValueError(f"no {variant} state machine for {task}")
    return table[task]
