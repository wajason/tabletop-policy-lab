"""Instructed pick: put only the block the instruction names into the storage box.

The toy blocks scene (bridge = green, cylinder = blue, triangle = red, and the storage box). Every
episode one block is the target, drawn at reset; the task text names it, by name ("the triangle") or
by colour ("the red object"), in the form chosen for the episode (Object Properties axis). The episode
succeeds when the target is inside the box and the other two blocks are not.

A policy that ignores the text can at best guess the target (one in three); following the instruction
needs language conditioning. The target is part of each episode's task text, so the verification
tools read it from the text (data_verification axes/task_target).
"""

from __future__ import annotations

import random

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from simulator.utils.domain_randomization import _episode_rng, _is_explicit_rollout_reset, _rollout_episode_id
from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import (
    TerminationsCfg as ToyTerminationsCfg,
    ToyBlocksCollectionEnvCfg,
)

BLOCK_NAMES = ("green_block", "blue_block", "red_block")
# Inside the box, in the box frame (same ranges as the toy blocks evaluation).
BOX_X_RANGE = (-0.1425, 0.1332)
BOX_Y_RANGE = (-0.0959, 0.0932)
BOX_Z_RANGE = (0.0, 0.11)


class choose_target_object(ManagerTermBase):
    """Reset event: each episode's target block, drawn with ``target_weights`` from a private RNG seeded with ``env.cfg.seed``.

    In ``scripts/rollout.py`` it depends on the seed and the counted episode only, like the other factors, and a reset
    within a round keeps it.

    (The parameter is not called ``weights``: collection_profile.apply_profile sets every event's ``weights``
    to the reference-form weights.)

    The target is kept in ``env.target_object_names[env_id]`` (read by ``task_text``) and in
    ``env.target_object_index`` (index into BLOCK_NAMES, read by the success term).
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        weights = cfg.params["target_weights"]
        unknown = sorted(set(weights) - set(BLOCK_NAMES))
        if unknown or not any(w > 0 for w in weights.values()):
            raise ValueError(f"target weights must give a positive weight to some of {BLOCK_NAMES}; got {weights}")
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:target_object")
        first = max(weights, key=weights.get)
        env.target_object_names = [first] * env.num_envs
        env.target_object_index = torch.full((env.num_envs,), BLOCK_NAMES.index(first), dtype=torch.long, device=env.device)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, target_weights: dict[str, float]):
        names = [n for n in BLOCK_NAMES if target_weights.get(n, 0) > 0]
        w = [target_weights[n] for n in names]
        ids = range(env.num_envs) if env_ids is None else sorted(env_ids.tolist())
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, "target_object", episode_id)
            name = rng.choices(names, weights=w)[0]
            env.target_object_names[env_id] = name
            env.target_object_index[env_id] = BLOCK_NAMES.index(name)


def blocks_in_box(env, storage_box_cfg: SceneEntityCfg) -> torch.Tensor:
    """(num_envs, 3) bool: is each block (BLOCK_NAMES order) inside the box, in the box frame."""
    box: RigidObject = env.scene[storage_box_cfg.name]
    inside = []
    for name in BLOCK_NAMES:
        offset = quat_apply_inverse(box.data.root_quat_w, env.scene[name].data.root_pos_w - box.data.root_pos_w)
        ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for axis, (low, high) in enumerate((BOX_X_RANGE, BOX_Y_RANGE, BOX_Z_RANGE)):
            ok &= (offset[:, axis] > low) & (offset[:, axis] < high)
        inside.append(ok)
    return torch.stack(inside, dim=1)


def only_target_in_box(env, storage_box_cfg: SceneEntityCfg) -> torch.Tensor:
    """Success: the target block is inside the box and the other two are not."""
    target = getattr(env, "target_object_index", None)
    if target is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    inside = blocks_in_box(env, storage_box_cfg)
    is_target = torch.nn.functional.one_hot(target, len(BLOCK_NAMES)).bool()
    return (inside == is_target).all(dim=1)


@configclass
class TerminationsCfg(ToyTerminationsCfg):
    success = DoneTerm(func=only_target_in_box, params={"storage_box_cfg": SceneEntityCfg("storage_box")})


@configclass
class ToyColorPickEnvCfg(ToyBlocksCollectionEnvCfg):
    """Toy blocks scene; the instruction names one block, which alone goes into the box."""

    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up the triangle and place it into the storage box."
    task_description_template: str = "pick up the {target} and place it into the storage box."
    # How often each block is the target (uniform). The reference forms are the toy task's.
    target_weights: dict[str, float] = {name: 1.0 / 3.0 for name in BLOCK_NAMES}

    def reference_text(self, form: str, target: str = "red_block") -> str:
        return self.task_description_template.format(target=self.object_references[target][form])

    def task_text(self, env, env_id: int = 0) -> str:
        forms = getattr(env, "object_reference_forms", None)
        targets = getattr(env, "target_object_names", None)
        if not forms or not targets:
            return self.task_description
        return self.reference_text(forms[env_id], targets[env_id])

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 30  # one block instead of three (the toy task allows 60 s)
        self.events.choose_target = EventTerm(func=choose_target_object, mode="reset",
                                              params={"target_weights": self.target_weights})
