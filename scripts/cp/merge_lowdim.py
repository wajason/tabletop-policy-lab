"""Merge low-dim datasets (LeRobot merge_datasets) and their meta/collection.json records.

Refuses to merge datasets whose policy input differs (environment-state frame, hand features, text
embedding), because the merged episodes would not share one observation format.

Usage: uv run --no-sync python scripts/cp/merge_lowdim.py OUT_NAME IN_NAME [IN_NAME ...]   (names under datasets/local/)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("datasets/local")


def records(name: str) -> list[dict]:
    p = ROOT / name / "meta" / "collection.json"
    r = json.loads(p.read_text()) if p.exists() else []
    return [x for x in (r if isinstance(r, list) else [r]) if isinstance(x, dict)]


def input_format(recs: list[dict]) -> tuple:
    def last(key, default):
        vals = [r[key] for r in recs if key in r]
        return vals[-1] if vals else default

    text = last("text_embedding", None)
    return (last("env_frame", "world"), int(last("ee_features", 0)), None if text is None else text.get("model"))


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    out, names = sys.argv[1], sys.argv[2:]
    if (ROOT / out).exists():
        raise SystemExit(f"{ROOT / out} exists")
    formats = {n: input_format(records(n)) for n in names}
    if len(set(formats.values())) > 1:
        raise SystemExit(f"input formats differ (env_frame, ee_features, text model): {formats}")
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sets = [LeRobotDataset(f"local/{n}", root=ROOT / n) for n in names]
    merged = merge_datasets(sets, output_repo_id=f"local/{out}", output_dir=ROOT / out)
    coll = [dict(r, merged_from=n) for n in names for r in records(n)]
    (ROOT / out / "meta" / "collection.json").write_text(json.dumps(coll, indent=2))
    print(f"merged {names} -> {out}: {merged.num_episodes} episodes, {merged.num_frames} frames; format {formats[names[0]]}")


if __name__ == "__main__":
    main()
