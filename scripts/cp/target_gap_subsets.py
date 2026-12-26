"""Three datasets of equal size that differ only in where a block starts when the instruction names it (HCIS-ToyColorPick).

Every subset holds the same number of episodes per target block and reference form (name, color). The start area of each
block is divided into three rows by its distance from the robot (y):
  gap1  a block is the target only when it starts in the nearest row; in the other two rows it is only a distractor
  gap2  the two nearest rows
  full  all three rows equally often, and at least 3 episodes in every cell of the Task Target requirement
The original axes (Object Poses, Image Augmentations, Object Properties) cannot tell them apart; Task Target can.

Usage: uv run --no-sync python scripts/cp/target_gap_subsets.py POOL OUT_PREFIX [--per_group 48] [--seed 0]
Writes datasets/local/<OUT_PREFIX>_{gap1,gap2,full}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("datasets/local")
# start areas of the requirement (my_specs/toy_color_pick/task_target.ttl): x0, x1, y0, y1
AREAS = {"green_block": (3.40, 3.50, 0.77, 0.87), "blue_block": (3.28, 3.38, 0.77, 0.87), "red_block": (3.34, 3.44, 0.67, 0.77)}
PHRASES = {"bridge": ("green_block", "name"), "green object": ("green_block", "color"), "cylinder": ("blue_block", "name"),
           "blue object": ("blue_block", "color"), "triangle": ("red_block", "name"), "red object": ("red_block", "color")}
ROWS = {"gap1": (0,), "gap2": (0, 1), "full": (0, 1, 2)}


def episodes(root: Path) -> pd.DataFrame:
    """One row per episode: target, reference form, row (0 = nearest to the robot) and column of the target's start cell."""
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    texts = {int(i): str(t) for t, i in tasks["task_index"].items()}
    cols = ["episode_index", "frame_index", "task_index", *(f"object_position.{b}" for b in AREAS)]
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(root.glob("data/**/*.parquet"))])
    out = []
    for ep, r in df[df.frame_index == 0].set_index("episode_index").sort_index().iterrows():
        block, form = next(v for k, v in PHRASES.items() if k in texts[int(r.task_index)])
        x0, x1, y0, y1 = AREAS[block]
        x, y = r[f"object_position.{block}"][:2]
        out.append((ep, block, form, min(2, max(0, int(3 * (y - y0) / (y1 - y0)))), min(2, max(0, int(3 * (x - x0) / (x1 - x0))))))
    return pd.DataFrame(out, columns=["episode", "block", "form", "row", "col"])


def select(eps: pd.DataFrame, rows: tuple[int, ...], per_group: int, rng: np.random.Generator) -> list[int]:
    """The same number of episodes for every block, form and allowed row; within a row the cells are filled evenly."""
    if per_group % len(rows):
        raise SystemExit(f"--per_group must be divisible by {len(rows)}")
    chosen: list[int] = []
    for (block, form, row), g in eps[eps.row.isin(rows)].groupby(["block", "form", "row"]):
        need = per_group // len(rows)
        if len(g) < need:
            raise SystemExit(f"only {len(g)} episodes with {block} by {form} in row {row}, {need} needed")
        order = [list(rng.permutation(c.episode.to_numpy())) for _, c in g.groupby("col")]
        while need:   # one from every column in turn, until a column is empty
            for c in order:
                if c and need:
                    chosen.append(int(c.pop()))
                    need -= 1
    return sorted(chosen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--per_group", type=int, default=48, help="episodes per target block and reference form")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eps = episodes(ROOT / a.pool)
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{a.pool}", root=ROOT / a.pool)
    records = json.loads((ROOT / a.pool / "meta" / "collection.json").read_text())
    for name, rows in ROWS.items():
        out = f"{a.out}_{name}"
        if (ROOT / out).exists():
            raise SystemExit(f"{ROOT / out} exists")
        keep = select(eps, rows, a.per_group, np.random.default_rng(a.seed))
        sub = delete_episodes(ds, sorted(set(range(ds.num_episodes)) - set(keep)), output_dir=ROOT / out, repo_id=f"local/{out}")
        note = f"{len(keep)} episodes of {a.pool}; a block is the target only in rows {rows} of 3 (0 = nearest to the robot)"
        (ROOT / out / "meta" / "collection.json").write_text(json.dumps([dict(r, subset=note, episodes=keep) for r in records], indent=2))
        t = eps[eps.episode.isin(keep)]
        print(f"{out}: {sub.num_episodes} episodes, {sub.num_frames} frames; target episodes per row and column:")
        print(pd.crosstab([t.block, t.row], t.col).to_string())


if __name__ == "__main__":
    main()
