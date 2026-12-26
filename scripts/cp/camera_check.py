"""Check the camera rendering of a task and measure its speed (needs a GPU with RT cores).

Holds the arm still for --steps control steps with --num_envs environments and both cameras, saves the front and
wrist image of env 0 as PNG, and prints one JSON line with env-steps per second (after a warm-up) and the GPU
memory in use. Rendering dominates the cost of recording and of image-policy evaluation, so this one minute
tells how long both will take on the machine.

Usage: python scripts/cp/camera_check.py --task HCIS-CutleryArrangement-SingleArm-v0 --num_envs 16 --out outputs/rtx/check --headless
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="HCIS-CutleryArrangement-SingleArm-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=240)
parser.add_argument("--warmup", type=int, default=60)
parser.add_argument("--out", type=Path, default=Path("outputs/rtx/check"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def _gpu_mem_mib() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:
        return -1


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_joint_position_actions()
    env_cfg.recorders = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    for _ in range(20):  # shader compilation, as rollout.py
        simulation_app.update()
    robot = env.scene["robot"]
    with torch.inference_mode():
        obs, _ = env.reset()
        hold = torch.cat([robot.data.joint_pos[:, :7].clone(), torch.ones(env.num_envs, 1, device=env.device)], dim=1)
        t0, k0 = None, 0
        for k in range(args_cli.steps):
            if k == args_cli.warmup:
                torch.cuda.synchronize()
                t0, k0 = time.time(), k
            obs, *_ = env.step(hold)
        torch.cuda.synchronize()
        dt = time.time() - t0
    from PIL import Image

    args_cli.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for cam in ("front", "wrist"):
        img = obs["policy"][cam][0].cpu().numpy()[..., :3]
        Image.fromarray(img).save(args_cli.out / f"{args_cli.task}_{cam}.png")
        stats[f"{cam}_mean"] = round(float(img.mean()), 1)
        stats[f"{cam}_std"] = round(float(img.std()), 1)
    rate = args_cli.num_envs * (args_cli.steps - k0) / dt
    print("CAMERA_CHECK " + json.dumps({"task": args_cli.task, "num_envs": args_cli.num_envs, "env_steps_per_s": round(rate, 1),
                                        "ms_per_step": round(1000 * dt / (args_cli.steps - k0), 1), "gpu_mem_mib": _gpu_mem_mib(),
                                        **stats}), flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
