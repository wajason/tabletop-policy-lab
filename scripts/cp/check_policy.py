"""Does a trained image policy load and act as in scripts/rollout.py? No simulator and no renderer needed.

The policy is loaded, its observations are prepared and its actions are read back exactly as the official rollout does
(same calls, same overrides, several robots in one batch). The observations come from recorded episodes, so the answer can be
compared with the recorded action, and one inference is timed.

Usage (simulator environment, the one the evaluation runs in):
    python scripts/cp/check_policy.py --checkpoint <pretrained_model folder> --dataset datasets/local/<name> [--batch 16] [--frames 8] [--json out.json]
Prints the parameters, the time and memory of one inference for the batch, and the mean absolute error of the first action per joint.
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--batch", type=int, default=16, help="robots per inference, as --num_envs of the rollout")
ap.add_argument("--frames", type=int, default=8, help="inferences")
ap.add_argument("--json", default=None)
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]


def official_methods() -> type:
    """The observation and action methods of LeRobotSyncPolicy, read from scripts/rollout.py (importing it would start Isaac Sim)."""
    tree = ast.parse((ROOT / "scripts/rollout.py").read_text())
    names = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_patch_lerobot_config", "_print_mapping_shapes", "_shape_summary"):
            names[node.name] = node
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_LEROBOT_INCOMPAT_CONFIG_FIELDS":
            names["fields"] = node
        if isinstance(node, ast.ClassDef) and node.name == "LeRobotSyncPolicy":
            names["policy"] = node
    from typing import Any

    space = {"torch": torch, "np": np, "Any": Any, "_json": json, "_Path": Path, "get_policy_class": get_policy_class,
             "make_pre_post_processors": make_pre_post_processors, "raw_observation_to_observation": raw_observation_to_observation,
             "populate_queues": populate_queues, "ACTION": ACTION, "OBS_IMAGES": OBS_IMAGES,
             "FRANKA_JOINT_NAMES": [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]}
    code = ast.Module(body=sorted(names.values(), key=lambda n: n.lineno), type_ignores=[])
    exec(compile(code, "scripts/rollout.py", "exec"), space)  # noqa: S102 - our own repository's file
    return space["LeRobotSyncPolicy"]


kind = json.loads((Path(args.checkpoint) / "config.json").read_text())["type"]
name = Path(args.dataset).name
ds = LeRobotDataset(f"local/{name}", root=args.dataset, video_backend="pyav")
policy = official_methods()(kind, args.checkpoint, {"front": (480, 640), "wrist": (480, 640)}, None, "cuda")
params = sum(p.numel() for p in policy.policy.parameters())
emb = Path(args.checkpoint) / "text_embedding.npz"
rng = np.random.default_rng(0)
errors, times = [], []
torch.cuda.reset_peak_memory_stats()
for k in range(args.frames + 1):  # the first inference includes the warm-up and is not counted
    rows = [ds[int(i)] for i in rng.integers(0, len(ds), args.batch)]
    image = lambda c: torch.stack([(r[f"observation.images.{c}"].permute(1, 2, 0) * 255).round().to(torch.uint8) for r in rows])  # noqa: E731
    obs = {"front": image("front"), "wrist": image("wrist"), "joint_pos": torch.stack([r["observation.state"] for r in rows]),
           "task_description": [r["task"] for r in rows]}
    policy.reset()
    if emb.exists():  # a Diffusion Policy with the sentence embedding: rollout_traced.py adds it in the same place
        prepare, extra = policy._prepare_observation, [r["observation.environment_state"] for r in rows]
        it = iter(extra)
        policy._prepare_observation = lambda raw: {**prepare(raw), "observation.environment_state": next(it)[None].cuda()}
    torch.cuda.synchronize(); t = time.perf_counter()  # noqa: E702
    act = policy.get_action(obs)
    torch.cuda.synchronize(); dt = time.perf_counter() - t  # noqa: E702
    if emb.exists():
        policy._prepare_observation = prepare
    assert act.shape == (args.batch, 8) and torch.isfinite(act).all(), act.shape
    if k:
        times.append(dt); errors.append((act - torch.stack([r["action"] for r in rows])).abs().mean(0).numpy())  # noqa: E702
out = {"checkpoint": args.checkpoint, "type": kind, "parameters": params, "batch": args.batch, "ms_per_inference": round(1000 * float(np.median(times)), 1),
       "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20), "first_action_mae": [round(float(e), 4) for e in np.mean(errors, 0)]}
print("CHECK_POLICY", json.dumps(out))
if args.json:
    Path(args.json).write_text(json.dumps(out, indent=1))
