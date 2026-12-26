"""Success terms of the three evaluation files, re-implemented on recorded object positions.

The state machines save an episode when their own ``check_success`` passes, but those checks are
looser than the success terms that rollout uses (cup stacking: +-5 cm vs +-2 cm; cutlery: 15 cm
radius vs a 10 cm square; toy blocks: +-12 cm vs the box footprint shrunk by 1 cm). This module
copies the evaluation terms verbatim so that a recorded episode can be judged by the same rule
that judges the policy.

Every function takes per-frame positions in the env-local frame (the frame of the
``object_position.<name>`` dataset columns) and returns a boolean array, one value per frame.
Fixed objects (plate, storage box) are not recorded; their nominal pose from the evaluation file
is used, which is exact unless the robot pushed them during the episode.
"""

from __future__ import annotations

import numpy as np

# eval/cutlery_arrangement_eval.py: PLATE_WORLD_POS, side_offset 0.12, half_size 0.05
PLATE_POS_XY = np.array([7.0, 2.9])
CUTLERY_SIDE_OFFSET = 0.12
CUTLERY_HALF_SIZE = 0.05

# eval/toy_blocks_collection_eval.py: storage_box init_state and the success ranges (box frame)
BOX_POS = np.array([3.0, 0.8, 0.36348])
BOX_QUAT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707])
BOX_X_RANGE = (-0.1425, 0.1332)
BOX_Y_RANGE = (-0.0959, 0.0932)
BOX_Z_RANGE = (0.0, 0.11)

# eval/cup_stacking_eval.py: xy_tolerance 0.02, z_range (0.08, 0.10)
CUP_XY_TOL = 0.02
CUP_Z_RANGE = (0.08, 0.10)


def cup_stacking(pos: dict[str, np.ndarray]) -> np.ndarray:
    """blue_cup_on_top_pink_cup: |dx|, |dy| <= 0.02 and 0.08 <= dz <= 0.10 (inclusive, as in the eval)."""
    off = pos["blue_cup"] - pos["pink_cup"]
    ok = np.all(np.abs(off[:, :2]) <= CUP_XY_TOL, axis=1)
    return ok & (off[:, 2] >= CUP_Z_RANGE[0]) & (off[:, 2] <= CUP_Z_RANGE[1])


def cutlery_arrangement(pos: dict[str, np.ndarray]) -> np.ndarray:
    """cutlery_arranged: fork in the square at -x of the plate, knife in the square at +x (inclusive)."""
    fork_off = pos["fork"][:, :2] - PLATE_POS_XY
    knife_off = pos["knife"][:, :2] - PLATE_POS_XY
    fork_in = np.all(np.abs(fork_off - np.array([-CUTLERY_SIDE_OFFSET, 0.0])) <= CUTLERY_HALF_SIZE, axis=1)
    knife_in = np.all(np.abs(knife_off - np.array([CUTLERY_SIDE_OFFSET, 0.0])) <= CUTLERY_HALF_SIZE, axis=1)
    return fork_in & knife_in


def _quat_apply_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (N, 3) by the inverse of the unit quaternion q (w, x, y, z)."""
    q = q_wxyz / np.linalg.norm(q_wxyz)
    w, xyz = q[0], -q[1:]  # conjugate
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def block_in_box(p: np.ndarray) -> np.ndarray:
    """Whether block roots p (N, 3) are strictly inside the ranges, in the box frame (the toy tasks' test)."""
    off = _quat_apply_inverse(BOX_QUAT_WXYZ, p - BOX_POS)
    ok = np.ones(len(off), dtype=bool)
    for axis, (low, high) in enumerate((BOX_X_RANGE, BOX_Y_RANGE, BOX_Z_RANGE)):
        ok &= (off[:, axis] > low) & (off[:, axis] < high)
    return ok


def toy_blocks_collection(pos: dict[str, np.ndarray]) -> np.ndarray:
    """toys_in_box: every block root strictly inside the ranges, in the box frame."""
    done = None
    for name in ("green_block", "blue_block", "red_block"):
        ok = block_in_box(pos[name])
        done = ok if done is None else done & ok
    return done


# The instructed pick: how an instruction can name its one target block ("pick up the <words> and place it into ...").
TARGET_WORDS = {"bridge": "green_block", "green object": "green_block", "cylinder": "blue_block",
                "blue object": "blue_block", "triangle": "red_block", "red object": "red_block"}


def target_of(text: str) -> str | None:
    """The block an instruction names, or None if it does not name exactly one."""
    found = {block for words, block in TARGET_WORDS.items() if f"pick up the {words} and " in text}
    return found.pop() if len(found) == 1 else None


def pair_of(text: str) -> tuple[str, str] | None:
    """The two blocks of "put the <first> into the storage box first, then the <second>.", or None for another text."""
    first = {b for w, b in TARGET_WORDS.items() if f"put the {w} into the storage box first" in text}
    second = {b for w, b in TARGET_WORDS.items() if f"then the {w}." in text}
    return (first.pop(), second.pop()) if len(first) == len(second) == 1 and first != second else None


def toy_color_sequence(pos: dict[str, np.ndarray], first: str, second: str) -> np.ndarray:
    """Both named blocks inside the box, the third outside, and the second never inside before the first had been (positions only)."""
    inside = {name: block_in_box(pos[name]) for name in ("green_block", "blue_block", "red_block")}
    (third,) = set(inside) - {first, second}
    wrong = np.logical_or.accumulate(inside[second] & ~np.logical_or.accumulate(inside[first]))
    return inside[first] & inside[second] & ~inside[third] & ~wrong


def toy_color_pick(pos: dict[str, np.ndarray], target: str) -> np.ndarray:
    """The target block inside the box and the other two outside (the success term of the instructed pick)."""
    done = block_in_box(pos[target])
    for name in ("green_block", "blue_block", "red_block"):
        if name != target:
            done = done & ~block_in_box(pos[name])
    return done


TASKS = {
    "cup_stacking": (cup_stacking, ("blue_cup", "pink_cup")),
    "cutlery_arrangement": (cutlery_arrangement, ("fork", "knife")),
    "toy_blocks_collection": (toy_blocks_collection, ("green_block", "blue_block", "red_block")),
}


def task_from_objects(object_names) -> str:
    """The task whose tracked objects match the dataset's object_position columns."""
    names = set(object_names)
    for task, (_, objs) in TASKS.items():
        if set(objs) <= names:
            return task
    raise ValueError(f"no task tracks the objects {sorted(names)}")
