"""Give two evaluations with one seed the same start states in every round, so that policies can be compared in pairs.

With one seed, the environments of the first round start alike for every policy. Later rounds do not: the start states
come from the global random stream, which also delivers the policy's sampling noise and the resets of episodes that ended
early, so what was drawn before depends on the policy. reseed_round() sets the streams before the reset of a later round.
The first round is untouched. Used on validation seeds (--paired); the public evaluation is run without it.
"""

from __future__ import annotations

import random

STRIDE = 100_003


def round_seed(seed: int, round_index: int) -> int:
    return int(seed) + STRIDE * int(round_index)


def reseed_round(env, seed: int, round_index: int) -> None:
    """Call before env.reset() of round ``round_index`` (0 = first: nothing happens)."""
    if round_index <= 0:
        return
    s = round_seed(seed, round_index)
    env.seed(s)
    # events with a random stream of their own (toy_color_pick: choose_target_object)
    for terms in getattr(env.event_manager, "_mode_term_cfgs", {}).values():
        for term in terms:
            if isinstance(getattr(term.func, "_rng", None), random.Random):
                term.func._rng = random.Random(f"{s}:{type(term.func).__name__}")
