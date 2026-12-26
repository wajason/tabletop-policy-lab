"""Dataset features and the physics-only environment of the low-dim recorders (record_lowdim.py, record_dagger.py).

Kept apart from the recorders, which start the simulator when imported.
"""

from __future__ import annotations

from lowdim_obs import env_state_names


def franka_joint_names() -> list[str]:
    from simulator import FRANKA_JOINT_NAMES

    return list(FRANKA_JOINT_NAMES)


def strip_cameras(env_cfg) -> None:
    """Remove the cameras and their observation terms (the RTX renderer does not start on GPUs without RT cores)."""
    env_cfg.scene.wrist = None
    env_cfg.scene.front = None
    env_cfg.observations.policy.wrist = None
    env_cfg.observations.policy.front = None


def physics_only(env_cfg) -> None:
    """No cameras, no recorder, no termination: the recorders run their own rounds."""
    strip_cameras(env_cfg)
    env_cfg.recorders = None
    env_cfg.terminations.time_out = None
    env_cfg.terminations.success = None


def lowdim_features(objects, lights, colored, ee_features: int = 0) -> dict:
    joints = franka_joint_names()
    names = env_state_names(objects, ee_features)
    f = {
        "observation.state": {"dtype": "float32", "shape": (9,), "names": [f"{j}.pos" for j in joints]},
        "observation.environment_state": {"dtype": "float32", "shape": (len(names),), "names": names},
        "action": {"dtype": "float32", "shape": (8,), "names": [f"{j}.pos" for j in joints[:7]] + ["gripper"]},
    }
    for o in objects:
        f[f"object_position.{o}"] = {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]}
    for light in lights:
        f[f"lighting.{light}"] = {"dtype": "float32", "shape": (2,), "names": ["intensity", "color_temperature"]}
    for o in colored:
        f[f"object_color.{o}"] = {"dtype": "float32", "shape": (3,), "names": ["r", "g", "b"]}
    return f
