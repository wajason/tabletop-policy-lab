"""Collection profiles: a versioned JSON file that states how one round of data is collected.

A profile overrides the parts of a task configuration that Data Collection §4 lists as adjustable,
without editing the task files, so every dataset can name the exact profile it was recorded with:

    {
      "task": "HCIS-CupStacking-SingleArm-v0",
      "init_pos":   {"blue_cup": [8.90, 6.48, 1.0]},                 # nominal start position
      "pose_ranges": {"blue_cup": {"x": [-0.12, 0.12], "y": [-0.12, 0.12]}},  # offsets from it
      "min_distance": 0.11,                                          # objects resampled when closer
      "light": {"intensity_range": [2000, 8500], "color_temperature_range": [2800, 6700]},
      "reference_weights": {"name": 0.5, "color": 0.5},
      "pair_weights": {"red_block>blue_block": 1.0}                  # ordered task only: the pairs that are recorded
    }

Every key is optional. ``apply_profile`` returns a list of human-readable changes, which the
recording scripts print and store next to the dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_profile(path: str | Path) -> dict[str, Any]:
    profile = json.loads(Path(path).read_text())
    profile.setdefault("_path", str(path))
    return profile


def _event_terms(env_cfg):
    """(name, term) of every event term attached to the config, including domain_randomize_<i>."""
    events = env_cfg.events
    for name, term in vars(events).items():
        if term is not None and hasattr(term, "params") and hasattr(term, "func"):
            yield name, term


def _as_range(value) -> tuple[float, float]:
    lo, hi = value
    if lo > hi:
        raise ValueError(f"range {value} has min > max")
    return (float(lo), float(hi))


def apply_profile(env_cfg, profile: dict[str, Any]) -> list[str]:
    changes: list[str] = []

    task = profile.get("task")
    for name, pos in profile.get("init_pos", {}).items():
        asset = getattr(env_cfg.scene, name, None)
        if asset is None:
            raise KeyError(f"profile init_pos: no scene entity '{name}' in {task}")
        old = tuple(asset.init_state.pos)
        asset.init_state.pos = tuple(float(v) for v in pos)
        changes.append(f"init_pos[{name}]: {old} -> {asset.init_state.pos}")

    ranges = profile.get("pose_ranges", {})
    seen = set()
    for ev_name, term in _event_terms(env_cfg):
        params = term.params
        if "pose_ranges" in params:  # simulator.utils.domain_randomization.reset_objects_apart
            for obj, rng in ranges.items():
                if obj in params["pose_ranges"]:
                    new = dict(params["pose_ranges"][obj])
                    new.update({k: _as_range(v) for k, v in rng.items()})
                    changes.append(f"{ev_name}.pose_ranges[{obj}]: {params['pose_ranges'][obj]} -> {new}")
                    params["pose_ranges"][obj] = new
                    seen.add(obj)
            if "min_distance" in profile:
                changes.append(f"{ev_name}.min_distance: {params['min_distance']} -> {profile['min_distance']}")
                params["min_distance"] = float(profile["min_distance"])
        elif "pose_range" in params and "asset_cfg" in params:  # leisaac randomize_object_uniform
            obj = params["asset_cfg"].name
            if obj in ranges:
                new = dict(params["pose_range"])
                new.update({k: _as_range(v) for k, v in ranges[obj].items()})
                changes.append(f"{ev_name}.pose_range[{obj}]: {params['pose_range']} -> {new}")
                params["pose_range"] = new
                seen.add(obj)
        elif "intensity_range" in params and "light" in profile:
            light = profile["light"]
            for key in ("intensity_range", "color_temperature_range"):
                if key in light:
                    changes.append(f"{ev_name}.{key}: {params.get(key)} -> {tuple(light[key])}")
                    params[key] = _as_range(light[key])
        elif "weights" in params and "reference_weights" in profile:  # choose_object_reference_forms
            params["weights"] = dict(profile["reference_weights"])
        elif "pair_weights" in params and "pair_weights" in profile:  # choose_target_pair
            changes.append(f"{ev_name}.pair_weights: {params['pair_weights']} -> {profile['pair_weights']}")
            params["pair_weights"] = dict(profile["pair_weights"])

    missing = set(ranges) - seen
    if missing:
        raise KeyError(f"profile pose_ranges: no randomization event for {sorted(missing)} in {task}")

    if "reference_weights" in profile:
        old = dict(env_cfg.reference_weights)
        env_cfg.reference_weights = dict(profile["reference_weights"])
        changes.append(f"reference_weights: {old} -> {env_cfg.reference_weights}")

    return changes
