"""Advanced task: put two of the three blocks into the storage box, in the order the instruction gives, and leave the third.

    "put the triangle into the storage box first, then the cylinder."

The scene is the toy blocks scene. Every episode an ordered pair of blocks is drawn at reset, so the same scene asks for six
different behaviours, and the order cannot be read off the final picture. An episode succeeds when both named blocks lie in the
box, the third does not, the first was in the box before the second, and everything has been let go and is at rest for one
second. Any other order ends the chance of success: the term remembers it.
"""

from __future__ import annotations

import itertools
import random

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from simulator.tasks.toy_color_pick.toy_color_pick_env_cfg import (
    BLOCK_NAMES,
    TerminationsCfg as PickTerminationsCfg,
    ToyColorPickEnvCfg,
    blocks_in_box,
)
from simulator.utils.domain_randomization import _episode_rng, _is_explicit_rollout_reset, _rollout_episode_id

PAIRS = tuple(f"{a}>{b}" for a, b in itertools.permutations(BLOCK_NAMES, 2))  # "first>second"
MAX_SHIFT, MIN_OPENING, HOLD_S = 0.005, 0.06, 1.0  # m, m (sum of both fingers; 0.08 = fully open), s


class choose_target_pair(ManagerTermBase):
    """Reset event: each episode's ordered pair, drawn with ``pair_weights`` from a private RNG seeded with ``env.cfg.seed``.

    As in the single pick task (choose_target_object), a rollout draws it from the seed and the number of the episode. Kept in
    ``env.target_object_names`` / ``env.target_object_index`` (the first block) and ``env.second_object_names`` /
    ``env.second_object_index``.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        weights = cfg.params["pair_weights"]
        unknown = sorted(set(weights) - set(PAIRS))
        if unknown or not any(w > 0 for w in weights.values()):
            raise ValueError(f"pair weights must give a positive weight to some of {PAIRS}; got {weights}")
        self._rng = random.Random(f"{env.cfg.seed if env.cfg.seed is not None else 0}:target_pair")
        first, second = max(weights, key=weights.get).split(">")
        for name, block in (("target", first), ("second", second)):
            setattr(env, f"{name}_object_names", [block] * env.num_envs)
            setattr(env, f"{name}_object_index", torch.full((env.num_envs,), BLOCK_NAMES.index(block), dtype=torch.long, device=env.device))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, pair_weights: dict[str, float]):
        names = [p for p in PAIRS if pair_weights.get(p, 0) > 0]
        w = [pair_weights[p] for p in names]
        for env_id in range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()):
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, "target_pair", episode_id)
            first, second = rng.choices(names, weights=w)[0].split(">")
            env.target_object_names[env_id], env.second_object_names[env_id] = first, second
            env.target_object_index[env_id], env.second_object_index[env_id] = BLOCK_NAMES.index(first), BLOCK_NAMES.index(second)


class OrderTracker:
    """Which blocks are in the box, and whether the order was kept: the second block never in the box before the first was."""

    def __init__(self, n: int, device) -> None:
        self.first_seen = torch.zeros(n, dtype=torch.bool, device=device)
        self.wrong = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, ids) -> None:
        self.first_seen[ids], self.wrong[ids] = False, False

    def update(self, inside: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """inside: (n, 3) bool. Returns (n,) bool: exactly the two named blocks are in the box and the order was kept."""
        rows = torch.arange(len(inside), device=inside.device)
        self.wrong |= inside[rows, second] & ~self.first_seen & ~inside[rows, first]
        self.first_seen |= inside[rows, first]
        wanted = torch.zeros_like(inside)
        wanted[rows, first] = wanted[rows, second] = True
        return (inside == wanted).all(dim=1) & ~self.wrong


class pair_put_down_in_order(ManagerTermBase):
    """Success: both named blocks in the box in the stated order, the third outside, released and at rest for ``HOLD_S``.

    At rest means that neither named block moves by more than ``MAX_SHIFT`` during that time. The velocity that the engine reports is
    not used: for blocks in contact it stays above 2 cm/s in 14 of 128 demonstrations while they move by less than 1 mm in a second.

    ``env.entry_steps`` (num_envs, 3) keeps, for the last finished episode of every environment, the step at which each block was
    in the box for the first time (-1 = never); scripts/cp/sequence_report.py reads from it which failures broke the order.
    """

    def __init__(self, cfg: DoneTerm, env):
        super().__init__(cfg, env)
        self._fingers = [i for i, n in enumerate(env.scene["robot"].joint_names) if "finger" in n]
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._needed = round(HOLD_S / env.step_dt)
        self._order = OrderTracker(env.num_envs, env.device)
        self._anchor = torch.zeros(env.num_envs, 2, 3, device=env.device)  # where the two blocks were when the waiting time began
        self._age = torch.zeros_like(self._steps)
        self._entry = torch.full((env.num_envs, len(BLOCK_NAMES)), -1, dtype=torch.long, device=env.device)
        env.entry_steps = self._entry.clone()

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._env.entry_steps[ids] = self._entry[ids]
        self._steps[ids], self._age[ids], self._entry[ids] = 0, 0, -1
        self._order.reset(ids)

    def __call__(self, env, storage_box_cfg: SceneEntityCfg) -> torch.Tensor:
        inside = blocks_in_box(env, storage_box_cfg)
        self._entry = torch.where(inside & (self._entry < 0), self._age.unsqueeze(1), self._entry)
        self._age += 1
        ok = self._order.update(inside, env.target_object_index, env.second_object_index)
        rows = torch.arange(env.num_envs, device=env.device)
        places = torch.stack([env.scene[n].data.root_pos_w for n in BLOCK_NAMES], dim=1)
        named = torch.stack([places[rows, env.target_object_index], places[rows, env.second_object_index]], dim=1)
        still = ((named - self._anchor).norm(dim=-1) < MAX_SHIFT).all(dim=1)
        self._anchor = torch.where((still & (self._steps > 0)).view(-1, 1, 1), self._anchor, named)
        ok = ok & (env.scene["robot"].data.joint_pos[:, self._fingers].sum(dim=1) > MIN_OPENING)
        self._steps = torch.where(ok, torch.where(still, self._steps, 0) + 1, 0)
        return self._steps >= self._needed


@configclass
class TerminationsCfg(PickTerminationsCfg):
    success = DoneTerm(func=pair_put_down_in_order, params={"storage_box_cfg": SceneEntityCfg("storage_box")})


@configclass
class ToyColorSequenceEnvCfg(ToyColorPickEnvCfg):
    """Toy blocks scene; the instruction names two blocks in an order, and only these go into the box."""

    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "put the triangle into the storage box first, then the cylinder."
    task_description_template: str = "put the {first} into the storage box first, then the {second}."
    pair_weights: dict[str, float] = {pair: 1.0 / 6.0 for pair in PAIRS}

    def reference_text(self, form: str, target: str = "red_block", second: str = "blue_block") -> str:
        return self.task_description_template.format(first=self.object_references[target][form], second=self.object_references[second][form])

    def task_text(self, env, env_id: int = 0) -> str:
        forms, first = getattr(env, "object_reference_forms", None), getattr(env, "target_object_names", None)
        second = getattr(env, "second_object_names", None)
        if not forms or not first or not second:
            return self.task_description
        return self.reference_text(forms[env_id], first[env_id], second[env_id])

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60  # as the toy blocks task
        self.events.choose_target = EventTerm(func=choose_target_pair, mode="reset", params={"pair_weights": self.pair_weights})
