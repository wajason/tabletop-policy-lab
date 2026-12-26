"""Success rate, duration and failures of the demonstrator of the ordered task, without cameras.

Every environment starts a new episode as soon as its own is over, as the recorder does (generate.py --async_reset), so this also
tests the per-environment reset of the state machine. An episode counts as a success when the task's own success term holds (order
kept, released, at rest for one second) within 10 s after the machine is done; how long that takes, and how far the named blocks
move in that last second, is written down too.

    python scripts/cp/probe_sequence_demo.py --sm_opts carry_chain=1,disturb=0.03,... --num_envs 128 --episodes 256 --out probe.json --headless
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="HCIS-ToyColorSequence-SingleArm-v0")
parser.add_argument("--sm_variant", default="v6")
parser.add_argument("--sm_opts", default="")
parser.add_argument("--profile", default="profiles/toy_color_sequence/r1_wide.json")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--episodes", type=int, default=256)
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(vars(args)).app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from simulator.datagen.state_machine.pick_place_v2 import DONE  # noqa: E402
from simulator.datagen.state_machine.variants import state_machine_class  # noqa: E402
from simulator.tasks.toy_color_pick.toy_color_pick_env_cfg import BLOCK_NAMES, blocks_in_box  # noqa: E402
from simulator.tasks.toy_color_sequence.toy_color_sequence_env_cfg import pair_put_down_in_order  # noqa: E402
from simulator.utils.collection_profile import apply_profile, load_profile  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sequence_report import classify  # noqa: E402

TAIL = 600  # steps after the machine is done in which the task's success term can still come true


def main() -> None:
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.use_joint_position_actions()
    cfg.seed, cfg.recorders = args.seed, None
    cfg.terminations.time_out = cfg.terminations.success = None  # this script ends the episodes
    for name in ("wrist", "front"):
        setattr(cfg.scene, name, None)
        setattr(cfg.observations.policy, name, None)
    apply_profile(cfg, load_profile(args.profile))
    env = gym.make(args.task, cfg=cfg).unwrapped
    machine = state_machine_class(args.task, args.sm_variant)()
    for option in filter(None, args.sm_opts.split(",")):
        key, value = option.split("=")
        assert hasattr(machine, key), key
        setattr(machine, key, float(value))
    n, box = env.num_envs, SceneEntityCfg("storage_box")
    rows, t0, total = [], time.time(), 0
    with torch.inference_mode():
        machine.setup(env)
        env.reset()
        machine.reset()
        steps, done_at = torch.zeros(n, dtype=torch.long, device=env.device), torch.full((n,), -1, dtype=torch.long, device=env.device)
        entry = torch.full((n, 3), -1, dtype=torch.long, device=env.device)
        term = pair_put_down_in_order(TerminationTermCfg(func=pair_put_down_in_order, params={"storage_box_cfg": box}), env)
        history = torch.zeros(61, n, 3, 3, device=env.device)  # block positions of the last second
        quota = torch.full((n,), max(args.episodes // n, 1))  # the same number of episodes in every environment: short ones are not preferred
        while int(quota.sum()) > 0:
            machine.pre_step(env)
            action = machine.get_action(env)
            env.step(action if getattr(machine, "executed_action", None) is None else machine.executed_action)
            machine.advance()
            steps += 1
            inside = blocks_in_box(env, box)
            entry = torch.where(inside & (entry < 0), steps.unsqueeze(1), entry)
            done_at = torch.where((machine._phase == DONE) & (done_at < 0), steps, done_at)
            good_now = term(env, box)
            history = torch.roll(history, 1, 0)
            history[0] = torch.stack([env.scene[b].data.root_pos_w for b in BLOCK_NAMES], dim=1)
            ends = ((done_at >= 0) & (good_now | (steps - done_at >= TAIL))) | (steps >= machine.MAX_ROUND_STEPS + TAIL)
            total += 1
            if total % 500 == 0:
                print(f"[probe] step {total}, {len(rows)} episodes, {sum(r['success'] for r in rows)} successful, {time.time() - t0:.0f} s", flush=True)
            if not bool(ends.any()):
                continue
            moved = (history - history[0]).norm(dim=-1).max(dim=0).values  # (n, 3)
            speed = torch.stack([env.scene[b].data.root_lin_vel_w.norm(dim=1) for b in BLOCK_NAMES], dim=1)
            for i in ends.nonzero().flatten().tolist():
                if quota[i] == 0:
                    continue
                quota[i] -= 1
                first, second = int(env.target_object_index[i]), int(env.second_object_index[i])
                good = bool(good_now[i])
                rows.append({"pair": f"{BLOCK_NAMES[first][0]}>{BLOCK_NAMES[second][0]}", "success": good, "outcome": classify(entry[i].cpu().numpy(), first, second, good),
                             "seconds": round(int(done_at[i] if done_at[i] >= 0 else steps[i]) / 60, 2), "phase": int(machine._phase[i]), "object": BLOCK_NAMES[int(machine._obj[i].clamp(max=2))],
                             "retries": int(machine._retries[i].sum()), "settle_s": round(int(steps[i] - done_at[i]) / 60, 2) if done_at[i] >= 0 else None,
                             "speed": [round(float(speed[i, k]), 4) for k in (first, second)], "moved_mm": [round(1000 * float(moved[i, k]), 2) for k in (first, second)]})
            ids = ends.nonzero().flatten()
            env.reset(env_ids=ids)
            machine.reset_envs(env, ids)
            term.reset(ids)
            steps[ids], done_at[ids], entry[ids] = 0, -1, -1
    good = sorted(r["seconds"] for r in rows if r["success"])
    settle, moved_mm = sorted(r["settle_s"] for r in rows if r["success"]), sorted(max(r["moved_mm"]) for r in rows if r["success"])
    out = {"episodes": len(rows), "success": len(good), "median_s": good[len(good) // 2] if good else None, "p95_s": good[int(0.95 * len(good))] if good else None,
           "max_s": good[-1] if good else None, "settle_s_median_p95_max": [settle[len(settle) // 2], settle[int(0.95 * len(settle))], settle[-1]] if settle else None,
           "moved_mm_median_max": [moved_mm[len(moved_mm) // 2], moved_mm[-1]] if moved_mm else None, "with_retry": sum(r["retries"] > 0 for r in rows), "outcomes": dict(Counter(r["outcome"] for r in rows)),
           "by_pair": {p: [sum(r["success"] for r in rows if r["pair"] == p), sum(r["pair"] == p for r in rows)] for p in sorted({r["pair"] for r in rows})},
           "sm_opts": args.sm_opts, "profile": args.profile, "seed": args.seed, "wall_s": round(time.time() - t0), "rows": rows}
    args.out.write_text(json.dumps(out, indent=1))
    print("[probe]", json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    for r in rows:
        if not r["success"]:
            print("[probe] failure", json.dumps(r), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import os
        import traceback

        traceback.print_exc()
        os._exit(1)
    simulation_app.close()
