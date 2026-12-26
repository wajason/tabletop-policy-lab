"""Audit a recorded dataset against the evaluation's success term (general environment).

For every episode, the evaluation success term (scripts/cp/eval_success.py) is evaluated on the
recorded object positions of every frame. An episode is *eval-consistent* when the term holds on
its last frame: the demonstration ends in a state that rollout would count as a success. The
first frame where the term holds is also reported; rollout stops an episode at that frame.

Usage:
    uv run python scripts/cp/audit_demos.py --dataset datasets/<HF_USER>/<repo_name> \
        [--json outputs/audit/<repo_name>.json]

The JSON lists the episodes to drop, which `lerobot-edit-dataset --operation.type delete_episodes`
accepts (see scripts/cp/filter_demos.sh).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_success import TASKS, pair_of, target_of, task_from_objects, toy_color_pick, toy_color_sequence  # noqa: E402


def load_frames(dataset: Path) -> pd.DataFrame:
    files = sorted((dataset / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {dataset / 'data'}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def audit(dataset: Path) -> dict:
    df = load_frames(dataset)
    pos_cols = [c for c in df.columns if c.startswith("object_position.")]
    objects = [c.split(".", 1)[1] for c in pos_cols]
    task = task_from_objects(objects)
    success_fn, needed = TASKS[task]
    targets = None
    if task == "toy_blocks_collection":  # the instructed pick tracks the same blocks; its instructions name one of them
        texts = pd.read_parquet(dataset / "meta" / "tasks.parquet").reset_index().set_index("task_index").iloc[:, 0]
        targets = {i: pair_of(t) or target_of(t) for i, t in texts.items()}
        if any(targets.values()):
            task = "toy_color_sequence" if any(isinstance(t, tuple) for t in targets.values()) else "toy_color_pick"
            if None in targets.values():
                raise SystemExit(f"instructions without a clear target: {[texts[i] for i, t in targets.items() if t is None]}")
        else:
            targets = None
    fps = json.loads((dataset / "meta" / "info.json").read_text())["fps"]

    episodes = []
    for ep, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        pos = {name: np.stack(g[f"object_position.{name}"].to_numpy()).astype(np.float64) for name in needed}
        target = None if targets is None else targets[int(g["task_index"].iloc[0])]
        ok = success_fn(pos) if target is None else toy_color_sequence(pos, *target) if isinstance(target, tuple) else toy_color_pick(pos, target)
        first = int(np.argmax(ok)) if ok.any() else None
        episodes.append(
            {
                "episode_index": int(ep),
                "num_frames": int(len(g)),
                "success_last_frame": bool(ok[-1]),
                "success_any_frame": bool(ok.any()),
                "first_success_frame": first,
                "first_success_s": None if first is None else round(first / fps, 3),
                "success_fraction_after_first": None if first is None else round(float(ok[first:].mean()), 3),
            }
        )

    drop = [e["episode_index"] for e in episodes if not e["success_last_frame"]]
    return {
        "dataset": str(dataset),
        "task": task,
        "fps": fps,
        "num_episodes": len(episodes),
        "num_success_last_frame": sum(e["success_last_frame"] for e in episodes),
        "num_success_any_frame": sum(e["success_any_frame"] for e in episodes),
        "drop_episode_indices": drop,
        "episodes": episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--json", type=Path, default=None, help="write the full result here")
    args = ap.parse_args()

    res = audit(args.dataset)
    n = res["num_episodes"]
    print(f"dataset : {res['dataset']}")
    print(f"task    : {res['task']}  ({n} episodes)")
    print(f"eval success on the last frame : {res['num_success_last_frame']}/{n}")
    print(f"eval success on any frame      : {res['num_success_any_frame']}/{n}")
    firsts = [e["first_success_s"] for e in res["episodes"] if e["first_success_s"] is not None]
    if firsts:
        print(f"first eval-success time (s)    : median {np.median(firsts):.2f}, max {max(firsts):.2f}")
    if res["drop_episode_indices"]:
        print(f"episodes failing the eval term at the end: {res['drop_episode_indices']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2))
        print(f"written : {args.json}")


if __name__ == "__main__":
    main()
