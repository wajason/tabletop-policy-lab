"""Scale the objects' positions to the same range as the joints.

LeRobot's Diffusion Policy maps observation.state (the joints) and the actions to [-1, 1] but passes
observation.environment_state through unchanged. In this project it holds positions in metres, whose standard
deviations are 0.03 to 0.17, so they enter the network several times smaller than the joints, and far smaller than a
sentence embedding appended to them (add_text_embedding.py). normalize_environment_state() adds the environment state to
the policy's normalization, with the dataset's ranges:

  - an entry that hardly varies (a block that never turns) keeps a range of at least 2 * floor, so that its noise is
    not blown up to the full scale;
  - the sentence embedding (entries named text_<k>) is left as it is.

The ranges are stored in the checkpoint like those of the joints, so the rollout scripts need no change.
"""

from __future__ import annotations

import copy

import numpy as np

KEY = "observation.environment_state"


def normalize_environment_state(config, stats: dict, names: list[str] | None = None, floor: float = 0.05) -> dict:
    """Switch the policy config to min-max scaling of the environment state; return the statistics to scale it with."""
    from lerobot.configs.types import NormalizationMode

    if KEY not in stats:
        return stats
    config.normalization_mapping = {**config.normalization_mapping, "ENV": NormalizationMode.MIN_MAX}
    stats = copy.deepcopy(stats)
    low, high = np.asarray(stats[KEY]["min"], np.float64), np.asarray(stats[KEY]["max"], np.float64)
    centre, half = (low + high) / 2, np.maximum((high - low) / 2, floor)
    text = np.array([str(n).startswith("text_") for n in names]) if names else np.zeros(len(low), bool)
    centre, half = np.where(text, 0.0, centre), np.where(text, 1.0, half)
    stats[KEY]["min"], stats[KEY]["max"] = (centre - half).astype(np.float32), (centre + half).astype(np.float32)
    print(f"[norm_env] {int((~text).sum())} entries scaled to [-1, 1] (half ranges {half[~text].min():.3f} to {half[~text].max():.3f}), "
          f"{int(text.sum())} text entries unchanged", flush=True)
    return stats
