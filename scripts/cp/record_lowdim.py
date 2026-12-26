"""Record a low-dimensional LeRobot dataset with a state machine, without cameras (simulator environment).

The low-dim track replaces the two camera images by the true object positions, so that the whole
loop (record, verify, train, evaluate, compare) runs on GPUs without RT cores. Every column that the
data verification reads is written exactly as LeRobotRecorderManager writes it:

  observation.state              (9,)  joint positions before the step (as the recorder)
  observation.environment_state  (3K,) positions of the K tracked objects before the step (policy input)
  action                         (8,)  the action applied in the step
  object_position.<name>         (3,)  position after the step (as the recorder: one step later)
  lighting.<light>               (2,)  intensity, colour temperature
  object_color.<name>            (3,)  diffuse colour of each referenced object
  task                                 the episode's task text (its reference form)

As the recorder, the first 5 steps after a reset are not written, and an episode is saved when the
state machine's success check passes (v1: its own check; v2: the evaluation term). With
``--trim`` an episode ends a few frames after its env finished, instead of at the end of the round
(v2 envs finish at different times; the original recorder keeps the idle tail).

The recording is resumable (scripts/cp/segmented_dataset.py): every round is committed as a finalized segment
under <dataset>.parts/, so a killed run loses at most the round in progress, and running the same command again
continues from the last commit (with a new seed for the new start). At the end the segments are merged into the
dataset. ``--fresh`` discards an unfinished recording instead of resuming it.

Usage:
    python scripts/cp/record_lowdim.py --task HCIS-CutleryArrangement-SingleArm-v0 --profile profiles/cutlery_arrangement/r1_wide.json \
        --sm_variant v2 --num_episodes 200 --num_envs 32 --seed 0 --repo_id local/cup_lowdim_r1 --headless
"""

from __future__ import annotations

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--profile", default=None)
parser.add_argument("--sm_variant", choices=("v1", "v2", "v3", "v4", "v5", "v6"), default="v1")
parser.add_argument("--sm_opts", default="")
parser.add_argument("--num_episodes", type=int, required=True, help="maximum attempts, successful or not")
parser.add_argument("--target_saved", type=int, default=None,
                    help="stop once this many episodes are saved (exactly this many are kept), for equal-size datasets")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--repo_id", required=True, help="<user>/<name>; written to datasets/<user>/<name>")
parser.add_argument("--targets", default=None,
                    help="targeted top-up (plan_topup.py JSON): per cell, confine that object to the cell and save the "
                         "requested number of episodes whose object starts inside it")
parser.add_argument("--env_frame", choices=("world", "robot"), default="world",
                    help="frame of observation.environment_state (policy input): env frame with world axes, or relative "
                         "to the robot base (LeRobot does not normalize ENV features; see convert_env_frame.py). "
                         "object_position.* (coverage factors) always stay in the env frame.")
parser.add_argument("--ee_features", nargs="?", type=int, const=1, default=0, choices=(0, 1, 2),
                    help="1: append the hand position and each object's position relative to the hand to "
                         "observation.environment_state; 2: also each object's yaw (scripts/cp/lowdim_obs.py)")
parser.add_argument("--dart_sigma", type=float, default=0.0,
                    help="DART-style noise injection: the executed arm joint targets get temporally correlated (OU) noise "
                         "with a stationary std drawn per episode from U(0, dart_sigma) rad; the recorded action stays the "
                         "state machine's clean target, so the demonstrations show how to correct a deviation. 0 = off")
parser.add_argument("--dart_theta", type=float, default=0.02, help="OU mean reversion per step (0.02: about 0.8 s)")
parser.add_argument("--trim", action="store_true", help="end each v2 episode 10 frames after its env finished")
parser.add_argument("--fresh", action="store_true", help="discard an unfinished recording of this dataset instead of resuming it")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine  # noqa: E402
from simulator.datagen.state_machine.cup_stacking_v2 import CupStackingStateMachineV2  # noqa: E402
from simulator.datagen.state_machine.cutlery_arrangement import CutleryArrangementStateMachine  # noqa: E402
from simulator.datagen.state_machine.pick_place_v2 import (  # noqa: E402
    CutleryArrangementStateMachineV2,
    ToyBlocksCollectionStateMachineV2,
)
from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine  # noqa: E402
from simulator.datagen.state_machine.color_pick_v2 import ToyColorPickStateMachineV2  # noqa: E402
from simulator.utils.collection_profile import apply_profile, load_profile  # noqa: E402
from simulator.utils.scene_factors import light_values, object_colors  # noqa: E402

SM = {
    "HCIS-CupStacking-SingleArm-v0": (CupStackingStateMachine, CupStackingStateMachineV2),
    "HCIS-CutleryArrangement-SingleArm-v0": (CutleryArrangementStateMachine, CutleryArrangementStateMachineV2),
    "HCIS-ToyBlocksCollection-SingleArm-v0": (ToyBlocksCollectionStateMachine, ToyBlocksCollectionStateMachineV2),
    "HCIS-ToyColorPick-SingleArm-v0": (None, ToyColorPickStateMachineV2),  # v2 only
    "HCIS-ToyColorSequence-SingleArm-v0": (None, None),  # --sm_variant v6
}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowdim_obs import env_state as lowdim_env_state, hand_index  # noqa: E402
from record_lowdim_features import lowdim_features, physics_only  # noqa: E402
from segmented_dataset import SegmentedDataset  # noqa: E402

SKIP_FRAMES = 5  # as LeRobotRecorderManager
TRIM_MARGIN = 10


def set_object_cell(env, obj: str, x, y) -> dict | None:
    """Confine one object's reset randomization to a rectangle; returns the previous ranges to restore."""
    init = env.scene[obj].cfg.init_state.pos
    rng = {"x": (x[0] - init[0], x[1] - init[0]), "y": (y[0] - init[1], y[1] - init[1])}
    em = env.event_manager
    for name in em.active_terms["reset"]:
        params = em.get_term_cfg(name).params  # the manager's own (deep-copied) cfg, read at every reset
        if "pose_ranges" in params and obj in params["pose_ranges"]:
            old = dict(params["pose_ranges"][obj])
            params["pose_ranges"][obj] = {**old, **rng}
            return {"term": name, "key": "pose_ranges", "old": old}
        if "pose_range" in params and getattr(params.get("asset_cfg"), "name", None) == obj:
            old = dict(params["pose_range"])
            params["pose_range"] = {**old, **rng}
            return {"term": name, "key": "pose_range", "old": old}
    raise KeyError(f"no reset event randomizes {obj}")


def restore_object_cell(env, obj: str, undo: dict) -> None:
    params = env.event_manager.get_term_cfg(undo["term"]).params
    if undo["key"] == "pose_ranges":
        params["pose_ranges"][obj] = undo["old"]
    else:
        params["pose_range"] = undo["old"]


def main() -> None:
    from simulator.datagen.state_machine.variants import state_machine_class

    try:
        sm_cls = state_machine_class(args_cli.task, args_cli.sm_variant)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device("keyboard")
    physics_only(env_cfg)
    profile = load_profile(args_cli.profile) if args_cli.profile else {}
    for line in apply_profile(env_cfg, profile):
        print(f"[profile] {line}", flush=True)
    objects = list(env_cfg.tracked_object_names)
    lights = list(env_cfg.recorded_light_names)
    colored = list(env_cfg.object_references)
    if args_cli.targets:
        jobs = json.loads(Path(args_cli.targets).read_text())
    else:
        jobs = [{"object": None, "episodes": args_cli.target_saved}]

    user, name = args_cli.repo_id.split("/")
    root = Path(os.environ.get("HF_LEROBOT_HOME", "datasets")) / user / name
    fingerprint = {k: getattr(args_cli, k) for k in ("task", "sm_variant", "sm_opts", "num_episodes", "target_saved",
                                                    "num_envs", "seed", "env_frame", "ee_features", "dart_sigma", "dart_theta", "trim")}
    fingerprint.update(profile=profile, targets=jobs if args_cli.targets else None)
    seg = SegmentedDataset(root, args_cli.repo_id, lowdim_features(objects, lights, colored, args_cli.ee_features), fingerprint,
                           fresh=args_cli.fresh, fps=60, robot_type="franka_panda", use_videos=False)
    seed = seg.start_seed(args_cli.seed)
    env_cfg.seed = seed
    if seg.resumed:
        print(f"[record] resuming {seg.parts}: {seg.counters}; seed of this start {seed}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    robot = env.scene["robot"]
    hand_idx = hand_index(robot)
    sm = sm_cls()
    sm_opts = {}
    for kv in filter(None, args_cli.sm_opts.split(",")):
        k, v = kv.split("=")
        sm_opts[k] = None if v == "None" else float(v)
        setattr(sm, k, sm_opts[k])
    sm.setup(env)
    env.reset()
    sm.reset()

    n = env.num_envs
    attempts = seg.counters.get("attempts", 0)
    saved = seg.counters.get("saved", 0)
    saved_by_job = seg.counters.get("saved_by_job", [0] * len(jobs))
    t0 = time.time()
    gen = torch.Generator(device=env.device).manual_seed(seed + 7919)  # noise stream, separate from the env's
    with torch.inference_mode():
      for j, job in enumerate(jobs):
        if job["episodes"] is not None and saved_by_job[j] >= job["episodes"]:
            continue  # finished before a resume
        undo = None
        if job["object"] is not None:
            undo = set_object_cell(env, job["object"], job["x"], job["y"])
            env.reset()
            sm.reset()
            print(f"[record] target {job['object']} x={job['x']} y={job['y']}: {job['episodes']} episodes", flush=True)
        job_saved = saved_by_job[j]
        while attempts < args_cli.num_episodes and simulation_app.is_running():
            if job["episodes"] is not None and job_saved >= job["episodes"]:
                break
            origins = env.scene.env_origins
            texts = [env_cfg.task_text(env, i) for i in range(n)]
            colors = object_colors(env.scene, colored, list(range(n)))
            frames = [[] for _ in range(n)]
            if args_cli.dart_sigma > 0:
                n_arm = robot.data.joint_pos.shape[1] - 2
                dart_std = args_cli.dart_sigma * torch.rand(n, 1, generator=gen, device=env.device)
                dart_noise = torch.zeros(n, n_arm, device=env.device)
                dart_keep = 1.0 - args_cli.dart_theta
                dart_scale = (1.0 - dart_keep**2) ** 0.5
            done_at = [None] * n
            step = 0
            while not sm.is_episode_done:
                sm.pre_step(env)
                q = robot.data.joint_pos.cpu().numpy().astype(np.float32)
                env_state = lowdim_env_state(env, objects, args_cli.env_frame, args_cli.ee_features, hand_idx).cpu().numpy()
                act = sm.get_action(env)  # recorded; with the state machine's option ``disturb`` another one is executed
                executed = act if getattr(sm, "executed_action", None) is None else sm.executed_action
                if args_cli.dart_sigma > 0:  # execute a perturbed target, record the clean one
                    eps = torch.randn(n, n_arm, generator=gen, device=env.device)
                    dart_noise = dart_keep * dart_noise + dart_scale * dart_std * eps
                    executed = executed.clone()
                    executed[:, :n_arm] += dart_noise.to(act.dtype)
                env.step(executed)
                sm.advance()
                step += 1
                if step <= SKIP_FRAMES:
                    continue
                act_np = act.cpu().numpy().astype(np.float32)
                post = {o: (env.scene[o].data.root_pos_w - origins).cpu().numpy().astype(np.float32) for o in objects}
                light = {lname: np.asarray(light_values(env.scene, lname, list(range(n))), dtype=np.float32) for lname in lights}
                for i in range(n):
                    fr = {"observation.state": q[i], "observation.environment_state": env_state[i].astype(np.float32),
                          "action": act_np[i], "task": texts[i]}
                    for o in objects:
                        fr[f"object_position.{o}"] = post[o][i]
                    for lname in lights:
                        fr[f"lighting.{lname}"] = light[lname][i]
                    for o in colored:
                        fr[f"object_color.{o}"] = np.asarray(colors[o][i], dtype=np.float32)
                    frames[i].append(fr)
                if hasattr(sm, "_phase"):  # v2: per-env phases; DONE is 8 (cup) or 99 (pick_place_v2)
                    done_code = 99 if hasattr(sm, "_obj") else 8
                    for i in torch.nonzero(sm._phase == done_code).flatten().tolist():
                        if done_at[i] is None:
                            done_at[i] = len(frames[i])
            ok = sm.success_mask(env).bool().cpu().tolist()
            for i in range(n):
                if not ok[i] or not frames[i]:
                    continue
                if job["episodes"] is not None and job_saved >= job["episodes"]:
                    break
                if job["object"] is not None:
                    px, py = frames[i][0][f"object_position.{job['object']}"][:2]
                    if not (job["x"][0] <= px <= job["x"][1] and job["y"][0] <= py <= job["y"][1]):
                        continue
                keep = frames[i]
                if args_cli.trim and done_at[i] is not None:
                    keep = keep[: done_at[i] + TRIM_MARGIN]
                seg.save_episode(keep)
                saved += 1
                job_saved += 1
            attempts += n
            saved_by_job[j] = job_saved
            seg.commit(attempts=attempts, saved=saved, saved_by_job=saved_by_job)  # a kill after this loses nothing
            print(f"[record] {attempts}/{args_cli.num_episodes} attempts, {saved} saved "
                  f"({sum(ok)}/{n} this round), {time.time() - t0:.0f}s", flush=True)
            env.reset()
            sm.reset()
        if undo is not None:
            restore_object_cell(env, job["object"], undo)
            if job_saved < job["episodes"]:
                print(f"[record] WARNING target {job['object']} {job['x']} {job['y']}: only {job_saved} saved", flush=True)
    recording = seg.record()
    seg.finish()
    meta = root / "meta" / "collection.json"
    sessions = json.loads(meta.read_text()) if meta.exists() else []
    sessions.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "track": "lowdim", "task": args_cli.task,
                     "seed": args_cli.seed, "num_envs": n, "attempts": attempts, "saved": saved, "recording": recording,
                     "state_machine": f"{sm_cls.__module__}.{sm_cls.__name__}", "sm_opts": sm_opts,
                     "trim": args_cli.trim, "profile": profile,
                     "env_frame": args_cli.env_frame, "ee_features": args_cli.ee_features, "dart_sigma": args_cli.dart_sigma,
                     "dart_theta": args_cli.dart_theta,
                     "targets": jobs if args_cli.targets else None})
    meta.write_text(json.dumps(sessions, indent=2))
    print(f"[record] done: {saved} episodes in {root}", flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
