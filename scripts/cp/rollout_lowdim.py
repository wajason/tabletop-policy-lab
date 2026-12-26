"""Evaluate a low-dim LeRobot policy in an evaluation file of eval/, without cameras (simulator environment).

Mirrors scripts/rollout.py: the same evaluation file (object positions, ranges, lighting, text forms,
success term, episode length), the same action space and robot gains, the same policy loading and
pre/post-processing, parallel rounds with each env's first outcome latched, and the same rollout log
(outputs/rollout/<timestamp>.jsonl), so that ``store.py compare`` and summarize_rollouts.py read it.
The only difference is the observation: joint positions plus the true positions of the tracked
objects (``observation.environment_state``) instead of the two camera images.

Usage:
    python scripts/cp/rollout_lowdim.py --task eval/cutlery_arrangement_eval.py --policy_type lerobot-diffusion \
        --policy_checkpoint_path outputs/train/<job>/checkpoints/last/pretrained_model \
        --eval_rounds 256 --num_envs 32 --seed 42 --headless
"""

from __future__ import annotations

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True, help="evaluation file, e.g. eval/cutlery_arrangement_eval.py")
parser.add_argument("--policy_type", required=True, help="lerobot-<type>, as rollout.py")
parser.add_argument("--policy_checkpoint_path", required=True)
parser.add_argument("--eval_rounds", type=int, default=50, help="total episodes over all envs")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--policy_action_horizon", type=int, default=None)
parser.add_argument("--episode_length_s", type=float, default=None)
parser.add_argument("--ddim_steps", type=int, default=None,
                    help="Diffusion only: sample with a DDIM scheduler and this many steps (same training noise schedule)")
parser.add_argument("--profile", default=None, help="optional collection profile applied to the eval env (shifted tests)")
parser.add_argument("--log", default=None, help="rollout log path (default outputs/rollout/<timestamp>_lowdim.jsonl)")
parser.add_argument("--env_frame", choices=("auto", "world", "robot"), default="auto",
                    help="frame of observation.environment_state: env frame (world axes) or relative to the robot base; "
                         "auto reads env_frame from the training dataset's meta/collection.json (default world)")
parser.add_argument("--push", type=float, default=0.0,
                    help="robustness test: smooth random offset of the hand while it is above the table, std per episode "
                         "from U(0, push) m (rollout_disturbances.py)")
parser.add_argument("--pos_error", type=float, default=0.0,
                    help="robustness test: the objects' positions are reported with a constant error per episode, "
                         "N(0, pos_error) m in x and y, until the hand is near (rollout_disturbances.py)")
parser.add_argument("--paired", action="store_true",
                    help="same start states in every round for every policy with this seed (paired_rounds.py)")
parser.add_argument("--table_z", type=float, default=0.7089, help="height of the table top in the env frame (--push)")
parser.add_argument("--steps_trace", default=None,
                    help="write every step of the first round (joints, action, hand and object positions) to this .npz")
parser.add_argument("--trace", default=None,
                    help="optional .npz with, per episode, the objects' start/last pose, highest point and tilt, the "
                         "joint positions and the step of the outcome (failure analysis)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
from pathlib import Path  # noqa: E402
import inspect  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import simulator.tasks  # noqa: E402,F401
from simulator.tasks.external import resolve_task  # noqa: E402
from simulator.utils.collection_profile import apply_profile, load_profile  # noqa: E402
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowdim_obs import env_state as lowdim_env_state, hand_index  # noqa: E402
from paired_rounds import reseed_round  # noqa: E402
from rollout_disturbances import PositionError, Push  # noqa: E402
from rollout_lowdim_policy import (  # noqa: E402
    load_policy,
    training_ee_features,
    training_env_frame,
    training_text_embedding,
)
from stage_trace import StageTrace  # noqa: E402


def reset_round(env, episode_start: int) -> None:
    """Same start states per counted episode as scripts/rollout.py (its reset_rollout_round), so runs can be compared in pairs."""
    env._rollout_episode_ids = [episode_start + i for i in range(env.num_envs)]
    env._rollout_explicit_reset = True
    try:
        env.reset()
    finally:
        env._rollout_explicit_reset = False


def main() -> None:
    task_id = resolve_task(args_cli.task)
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_joint_position_actions()  # same action space and gains as rollout.py
    env_cfg.seed = args_cli.seed
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    env_cfg.scene.wrist = None
    env_cfg.scene.front = None
    env_cfg.observations.policy.wrist = None
    env_cfg.observations.policy.front = None
    env_cfg.recorders = None
    profile = load_profile(args_cli.profile) if args_cli.profile else {}
    for line in apply_profile(env_cfg, profile):
        print(f"[profile] {line}", flush=True)
    env = gym.make(task_id, cfg=env_cfg).unwrapped
    objects = list(env_cfg.tracked_object_names)

    ckpt = args_cli.policy_checkpoint_path
    policy, pre, post = load_policy(args_cli.policy_type, ckpt, args_cli.device, args_cli.ddim_steps, args_cli.policy_action_horizon)
    if args_cli.ddim_steps is not None:
        print(f"[lowdim] DDIM sampling with {args_cli.ddim_steps} steps", flush=True)
    env_frame = training_env_frame(ckpt) if args_cli.env_frame == "auto" else args_cli.env_frame
    text_cfg = training_text_embedding(ckpt)
    ee_features = training_ee_features(ckpt)
    obs_hand_idx = hand_index(env.scene["robot"])
    text_encoder = None
    if text_cfg is not None:  # language-conditioned low-dim policy: same frozen encoder as in training
        from text_embed import TextEncoder

        text_encoder = TextEncoder(text_cfg["model"], text_cfg["scale"], clauses=text_cfg.get("clauses", 1))
        print(f"[lowdim] text embedding {text_cfg}", flush=True)
    print(f"[lowdim] policy {policy.config.type}: n_action_steps={getattr(policy.config, 'n_action_steps', None)}, "
          f"objects={objects}, episode_length_s={env_cfg.episode_length_s}, env_frame={env_frame}, "
          f"text_embedding={text_cfg is not None}, ee_features={ee_features}", flush=True)

    with torch.inference_mode():
        reset_round(env, 0)
        push = Push(env, obs_hand_idx, args_cli.push, args_cli.seed, args_cli.table_z) if args_cli.push > 0 else None
        pos_error = PositionError(env, obs_hand_idx, objects, args_cli.pos_error, args_cli.seed) if args_cli.pos_error > 0 else None
        eval_file = os.path.relpath(inspect.getsourcefile(type(env_cfg)))
        header = {"eval_file": eval_file, "eval_sha256": file_sha256(eval_file), "task": task_id,
                  "seed": args_cli.seed, "checkpoint": ckpt, "num_envs": env.num_envs,
                  "episode_length_s": env_cfg.episode_length_s, "robot_base": asset_pose(env.scene, "robot"),
                  "fixed_objects": {n: asset_pose(env.scene, n) for n in getattr(env_cfg, "fixed_object_names", [])},
                  "track": "lowdim", "profile": profile, "ddim_steps": args_cli.ddim_steps,
                  "policy_action_horizon": args_cli.policy_action_horizon, "env_frame": env_frame,
                  "text_embedding": text_cfg, "ee_features": ee_features, "paired": args_cli.paired, "push": args_cli.push, "pos_error": args_cli.pos_error}
        path = args_cli.log or os.path.join("outputs", "rollout", f"{time.strftime('%Y%m%d-%H%M%S')}_lowdim.jsonl")
        log = RolloutLogWriter(path, header)

        n = env.num_envs
        done_eps = succ = 0
        trace: dict[str, list] = {k: [] for k in ("start_pos", "last_pos", "max_z", "last_tilt", "max_tilt",
                                                   "last_joint", "steps", "success", "last_hand", "min_hand_obj",
                                                   "min_grip", "close_hand_obj", "close_step", "close_tilt",
                                                   "other_start", "other_last", "first_in_box", "entry_steps")}
        robot = env.scene["robot"]
        others = [o for o in env.scene.rigid_objects if o not in objects]  # e.g. the plate, which a policy can push away
        every: dict[str, list] = {k: [] for k in ("q", "qd", "action", "hand", "obj", "quat", "other", "done")}  # --steps_trace
        hand_idx = robot.find_bodies("panda_hand")[0][0]

        def snapshot() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Object positions (env frame), tilt from upright (rad) and joint positions, per env."""
            pos = torch.stack([env.scene[o].data.root_pos_w - env.scene.env_origins for o in objects], dim=1)
            q = torch.stack([env.scene[o].data.root_quat_w for o in objects], dim=1)  # w, x, y, z
            tilt = torch.arccos((1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)).clamp(-1, 1))
            return pos, tilt, robot.data.joint_pos.clone()

        def hand_pos() -> torch.Tensor:
            return robot.data.body_pos_w[:, hand_idx] - env.scene.env_origins

        def other_pos() -> torch.Tensor:
            """(num_envs, len(others), 3): positions of the rigid objects that the task does not move."""
            pos = [env.scene[o].data.root_pos_w - env.scene.env_origins for o in others]
            return torch.stack(pos, dim=1) if pos else torch.zeros(env.num_envs, 0, 3, device=env.device)

        stages = StageTrace(env, objects, hand_idx) if args_cli.trace else None
        rounds = 0
        needs_reset = False
        t0 = time.time()
        while done_eps < args_cli.eval_rounds and simulation_app.is_running():
            batch = min(n, args_cli.eval_rounds - done_eps)
            if needs_reset:
                if args_cli.paired:
                    reseed_round(env, args_cli.seed, rounds)
                reset_round(env, done_eps)
            needs_reset = True
            rounds += 1
            if stages is not None:
                stages.start_round()
            factors = start_factors(env.scene, env_cfg, range(batch))
            texts = [env_cfg.task_text(env, e) for e in range(n)]
            text_emb = (torch.from_numpy(text_encoder.encode(texts)).to(env.device)
                        if text_encoder is not None else None)
            policy.reset()
            for test in (push, pos_error):
                if test is not None:
                    test.reset()
            done = torch.zeros(n, dtype=torch.bool, device=env.device)
            success = torch.zeros(n, dtype=torch.bool, device=env.device)
            first_in_box = torch.full((n,), -1, dtype=torch.long, device=env.device)
            entry_steps = torch.full((n, len(objects)), -1, dtype=torch.long, device=env.device)
            if args_cli.trace:
                pos0, tilt0, joint0 = snapshot()
                last_pos, last_tilt, last_joint = pos0.clone(), tilt0.clone(), joint0
                max_z, max_tilt = pos0[..., 2].clone(), tilt0.clone()
                steps = torch.zeros(n, dtype=torch.long, device=env.device)
                last_hand, other0 = hand_pos(), other_pos()
                other_last = other0.clone()
                min_hand_obj = (pos0 - last_hand[:, None]).norm(dim=-1)
                min_grip = joint0[:, -2:].sum(dim=1)
                open_width = float(min_grip.max())
                # hand minus object position and hand tilt at the first step the fingers start closing
                close_hand_obj = torch.full_like(pos0, float("nan"))
                close_step = torch.full((n,), -1, dtype=torch.long, device=env.device)
                close_tilt = torch.full((n,), float("nan"), device=env.device)
            while True:
                if args_cli.trace:  # state before this step; kept for envs that finish on it (they reset inside step)
                    pos, tilt, joint = snapshot()
                    live = ~done
                    last_pos[live], last_tilt[live], last_joint[live] = pos[live], tilt[live], joint[live]
                    max_z[live] = torch.maximum(max_z[live], pos[live][..., 2])
                    max_tilt[live] = torch.maximum(max_tilt[live], tilt[live])
                    steps[live] += 1
                    hand = hand_pos()
                    last_hand[live], other_last[live] = hand[live], other_pos()[live]
                    d = (pos - hand[:, None]).norm(dim=-1)
                    min_hand_obj[live] = torch.minimum(min_hand_obj[live], d[live])
                    min_grip[live] = torch.minimum(min_grip[live], joint[live][:, -2:].sum(dim=1))
                    closing = live & (close_step < 0) & (joint[:, -2:].sum(dim=1) < open_width - 0.01)
                    if bool(closing.any()):
                        close_hand_obj[closing] = (hand[:, None] - pos)[closing]
                        close_step[closing] = steps[closing]
                        hq = robot.data.body_quat_w[:, hand_idx]
                        # angle between the hand's z axis and world down (0 = pointing straight down)
                        hz = 1 - 2 * (hq[:, 1] ** 2 + hq[:, 2] ** 2)
                        close_tilt[closing] = torch.arccos((-hz).clamp(-1, 1))[closing]
                # policy input: object positions in the training frame (+ hand features), as recorded (lowdim_obs.py)
                state_env = lowdim_env_state(env, objects, env_frame, ee_features, obs_hand_idx,
                                             None if pos_error is None else pos_error.now())
                obs = {
                    "observation.state": env.scene["robot"].data.joint_pos.float(),
                    "observation.environment_state": torch.cat(
                        [state_env] + ([text_emb] if text_emb is not None else []), dim=1).float(),
                    "task": texts,
                }
                raw = policy.select_action(pre(obs))
                action = post(raw).to(env.device)
                if stages is not None:
                    stages.before_step(action, done)
                if args_cli.steps_trace and done_eps == 0:
                    for k, v in (("q", robot.data.joint_pos), ("qd", robot.data.joint_vel), ("action", action), ("hand", hand_pos()),
                                 ("obj", snapshot()[0]), ("other", other_pos()), ("done", done),
                                 ("quat", torch.stack([env.scene[o].data.root_quat_w for o in objects], dim=1))):
                        every[k].append(v.cpu().numpy().copy())
                if push is not None:
                    action = action.clone()
                    action[:, :7] += push.joint_offset().to(action.dtype)
                _, _, terminated, truncated, _ = env.step(action)
                newly = (terminated | truncated) & ~done
                success |= terminated & newly
                if hasattr(env, "first_in_box"):  # toy_color_pick_putdown_eval.py: when the original success term first held
                    first_in_box[newly] = env.first_in_box[newly]
                if hasattr(env, "entry_steps"):  # toy_color_sequence: when each block was first in the box (order of BLOCK_NAMES)
                    entry_steps[newly] = env.entry_steps[newly]
                done |= terminated | truncated
                if bool(done.all()):
                    break
            if args_cli.steps_trace and done_eps == 0:
                np.savez_compressed(args_cli.steps_trace, objects=np.array(objects), others=np.array(others, dtype=str),
                                    success=success.cpu().numpy(), **{k: np.stack(v) for k, v in every.items()})
            for e in range(batch):
                log.write_episode(done_eps + e, "succeeded" if success[e] else "failed", factors[e], texts[e])
            if args_cli.trace:
                for k, v in (("start_pos", pos0), ("last_pos", last_pos), ("max_z", max_z), ("last_tilt", last_tilt),
                             ("max_tilt", max_tilt), ("last_joint", last_joint), ("steps", steps), ("success", success),
                             ("last_hand", last_hand), ("min_hand_obj", min_hand_obj), ("min_grip", min_grip),
                             ("close_hand_obj", close_hand_obj), ("close_step", close_step), ("close_tilt", close_tilt),
                             ("other_start", other0), ("other_last", other_last), ("first_in_box", first_in_box),
                             ("entry_steps", entry_steps)):
                    trace[k].append(v[:batch].cpu().numpy())
                stages.end_round(batch)
            log.flush()
            succ += int(success[:batch].sum())
            done_eps += batch
            print(f"[lowdim] {done_eps}/{args_cli.eval_rounds} episodes, success {succ / done_eps:.3f} "
                  f"[{succ}/{done_eps}], {time.time() - t0:.0f}s", flush=True)
        log.close()
        if args_cli.trace:
            np.savez_compressed(args_cli.trace, objects=np.array(objects), others=np.array(others, dtype=str),
                                **{k: np.concatenate(v) for k, v in trace.items()}, **stages.arrays())
            print(f"[lowdim] trace {args_cli.trace}", flush=True)
        print(f"[lowdim] final success rate {succ / max(done_eps, 1):.3f} [{succ}/{done_eps}]; log {path}", flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
