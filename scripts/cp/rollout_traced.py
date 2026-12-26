"""The official rollout (scripts/rollout.py, unchanged) with a read-only observer (failure traces), less copying,
and the instruction for policies that take it as a sentence embedding.

scripts/rollout.py is loaded as a module and its main() is run as it is: the environment, the policy path, the
episode logic, the printed success rate and the rollout log are the official ones. Before main() starts, the
step/reset/close methods of the environment class are wrapped to read the scene; nothing is written to the
simulation, so results equal those of the official script.

    --trace FILE.npz   per episode (first outcome of each env and round, as rollout.py counts it): start and last
                       object positions, trajectory at 10 Hz (objects, hand, finger opening), every closing of the
                       gripper (step, hand and object positions), success, length. The state before each step is
                       kept, because an env that finishes is reset inside step().
Two more things are wrapped, neither changes the actions of a policy that the official script can run:
  - LeRobotSyncPolicy.get_action copies all camera images to the CPU once per env and step, and prepares images that
    the policy never looks at while it executes the rest of a predicted action sequence. The wrapper copies them once
    per step, and skips the observation when no coming inference reads it (tests/test_rollout_policy_wrapper.py).
  - A checkpoint with a text_embedding.npz (add_text_embedding.py) gets the embedding of each episode's instruction as
    observation.environment_state (language-conditioned Diffusion Policy).

    --paired           the same start states in every round for every policy with this seed (paired_rounds.py). Only for
                       comparing policies on validation seeds: it changes the starts of all rounds but the first.

Usage (simulator environment; all other flags are rollout.py's):
    python scripts/cp/rollout_traced.py --trace out.npz -- \\
        --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-diffusion --policy_checkpoint_path=... \\
        --device=cuda --enable_cameras --headless --eval_rounds=256 --num_envs=32
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--trace", type=Path, default=None)
ap.add_argument("--paired", action="store_true")
ap.add_argument("--traj_hz", type=int, default=10)
ours, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

ROOT = Path(__file__).resolve().parents[2]
sys.argv = [str(ROOT / "scripts" / "rollout.py"), *rest]
spec = importlib.util.spec_from_file_location("rollout_official", ROOT / "scripts" / "rollout.py")
official = importlib.util.module_from_spec(spec)
sys.modules["rollout_official"] = official
spec.loader.exec_module(official)  # parses the official flags and starts the simulator; main() has not run

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from paired_rounds import reseed_round  # noqa: E402

STEP_HZ = 60


class Observer:
    def __init__(self) -> None:
        self.round = -1
        self.steps = 0
        self.rows: list[dict] = []
        self.objects: list[str] = []

    # ---- hooks ------------------------------------------------------------------------------------
    def on_reset(self, env) -> None:
        self._finish_round(env)
        self.round += 1
        self.steps = 0
        n = env.num_envs
        if not self.objects:
            self.objects = [o for o in getattr(env.cfg, "tracked_object_names", []) if o in env.scene.rigid_objects]
            robot = env.scene["robot"]
            self.hand = robot.find_bodies("panda_hand")[0][0]
            self.others = [o for o in env.scene.rigid_objects if o not in self.objects]  # e.g. the plate
        self.done = np.zeros(n, dtype=bool)
        self.success = np.zeros(n, dtype=bool)
        self.done_step = np.full(n, -1)
        self.first = np.full(n, -1)
        self.entry = np.full((n, 3), -1)
        self.closed = np.zeros(n, dtype=bool)
        self.traj = [[] for _ in range(n)]
        self.closings = [[] for _ in range(n)]
        self.start = self._state(env)
        self.last = self.start.copy()

    def before_step(self, env, action) -> None:
        st = self._state(env)
        act = action.detach().cpu().numpy()
        every = max(STEP_HZ // ours.traj_hz, 1)
        for i in range(env.num_envs):
            if self.done[i]:
                continue
            self.last[i] = st[i]
            if self.steps % every == 0:
                self.traj[i].append(st[i])
            closing = act[i, 7] < 0
            if closing and not self.closed[i]:
                self.closings[i].append(np.concatenate([[self.steps], st[i]]))
            self.closed[i] = closing

    def after_step(self, env, out) -> None:
        _, _, terminated, truncated, _ = out
        term = terminated.detach().cpu().numpy().astype(bool)
        trunc = truncated.detach().cpu().numpy().astype(bool)
        newly = (term | trunc) & ~self.done
        self.success |= newly & term
        self.done_step[newly] = self.steps
        if hasattr(env, "first_in_box"):  # eval/toy_color_pick_putdown_eval.py: when the original success term first held
            self.first[newly] = env.first_in_box.cpu().numpy()[newly]
        if hasattr(env, "entry_steps"):  # toy_color_sequence: when each block was first in the box (order of BLOCK_NAMES)
            self.entry[newly] = env.entry_steps.cpu().numpy()[newly]
        self.done |= term | trunc
        self.steps += 1

    def finish(self, env) -> None:
        self._finish_round(env)
        if ours.trace is None or not self.rows:
            return
        ours.trace.parent.mkdir(parents=True, exist_ok=True)
        obj = np.empty(len(self.rows), dtype=object)
        clo = np.empty(len(self.rows), dtype=object)
        for k, r in enumerate(self.rows):
            obj[k] = r["traj"]
            clo[k] = r["closings"]
        np.savez_compressed(ours.trace, objects=np.array(self.objects), columns=np.array(self.columns()),
                            traj_hz=ours.traj_hz, success=np.array([r["success"] for r in self.rows]),
                            steps=np.array([r["steps"] for r in self.rows]), round=np.array([r["round"] for r in self.rows]),
                            env=np.array([r["env"] for r in self.rows]),
                            first_in_box=np.array([r["first"] for r in self.rows]),
                            entry_steps=np.stack([r["entry"] for r in self.rows]), start=np.stack([r["start"] for r in self.rows]),
                            last=np.stack([r["last"] for r in self.rows]), traj=obj, closings=clo)
        print(f"[traced] {len(self.rows)} episodes -> {ours.trace}", flush=True)

    # ---- helpers ----------------------------------------------------------------------------------
    def columns(self) -> list[str]:
        cols = []
        for o in self.objects:
            cols += [f"{o}.x", f"{o}.y", f"{o}.z", f"{o}.qw", f"{o}.qx", f"{o}.qy", f"{o}.qz"]
        return cols + ["hand.x", "hand.y", "hand.z", "fingers"] + [f"{o}.{k}" for o in self.others for k in "xyz"]

    def _state(self, env) -> np.ndarray:
        origins = env.scene.env_origins
        parts = []
        for o in self.objects:
            d = env.scene[o].data
            parts += [d.root_pos_w - origins, d.root_quat_w]
        robot = env.scene["robot"]
        parts += [robot.data.body_pos_w[:, self.hand] - origins, robot.data.joint_pos[:, -2:].sum(dim=1, keepdim=True)]
        parts += [env.scene[o].data.root_pos_w - origins for o in self.others]
        return torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)

    def _finish_round(self, env) -> None:
        if self.round < 0 or self.steps == 0:
            return
        for i in range(env.num_envs):
            self.rows.append({"round": self.round, "env": i, "success": bool(self.success[i]),
                              "steps": int(self.done_step[i] if self.done_step[i] >= 0 else self.steps),
                              "first": int(self.first[i]), "entry": self.entry[i].copy(), "start": self.start[i], "last": self.last[i],
                              "traj": np.stack(self.traj[i]) if self.traj[i] else np.zeros((0, len(self.columns())), np.float32),
                              "closings": np.stack(self.closings[i]) if self.closings[i] else np.zeros((0, len(self.columns()) + 1))})


observer = Observer()
_step, _reset, _close = ManagerBasedRLEnv.step, ManagerBasedRLEnv.reset, ManagerBasedRLEnv.close


def step(self, action):
    observer.before_step(self, action)
    out = _step(self, action)
    observer.after_step(self, out)
    return out


def reset(self, *args, **kwargs):
    if ours.paired:
        reseed_round(self, self.cfg.seed, observer.round + 1)
    out = _reset(self, *args, **kwargs)
    observer.on_reset(self)
    return out


def close(self, *args, **kwargs):
    observer.finish(self)
    return _close(self, *args, **kwargs)


ManagerBasedRLEnv.step, ManagerBasedRLEnv.reset, ManagerBasedRLEnv.close = step, reset, close

from rollout_policy_wrapper import wrap  # noqa: E402

wrap(official)

if __name__ == "__main__":
    try:
        official.main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
