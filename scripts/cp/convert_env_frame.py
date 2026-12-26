"""Copy a low-dim dataset with the object positions expressed relative to the robot base.

LeRobot's Diffusion Policy and ACT normalize STATE and ACTION features but not ENV features
(``observation.environment_state``): their default normalization maps have no ENV entry, so the
object positions reach the network as raw scene coordinates (x about 9.0, y about 6.4 m for the cups),
where the part that matters (a few centimetres) is a tiny change on a large constant. Min-max or
mean-std normalization is not a fix: an object that never moves in the demonstrations (the pink cup)
has a z range of 4 mm, so the 3 cm fall of a freshly spawned object becomes a value of about 17.

This script subtracts the robot base position (env frame, world axes) from every object position, in
the frames, in the per-episode statistics and in meta/stats.json. Nothing else changes, so a policy
trained on the copy differs from one trained on the original only in this input representation.
rollout_lowdim.py reads ``env_frame`` from meta/collection.json and applies the same offset.

Usage: uv run --no-sync python scripts/cp/convert_env_frame.py SRC_ROOT DST_ROOT --robot_base 9.0 6.0 0.9
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

KEY = "observation.environment_state"
SHIFTED_STATS = ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99")  # std and count do not change


def shift_list_column(table: pa.Table, name: str, offset: np.ndarray) -> pa.Table:
    col = table.column(name).combine_chunks()
    values = np.asarray(col.flatten().to_numpy(zero_copy_only=False), dtype=np.float64).reshape(len(col), -1)
    shifted = (values - offset).astype(np.float32 if pa.types.is_float32(col.type.value_type) else np.float64)
    arr = pa.FixedSizeListArray.from_arrays(pa.array(shifted.reshape(-1), type=col.type.value_type), len(offset)) \
        if pa.types.is_fixed_size_list(col.type) else pa.array(list(shifted), type=col.type)
    return table.set_column(table.column_names.index(name), name, arr)


def dataset_env_frame(collection: list | dict) -> str:
    """Frame of observation.environment_state: the last record of meta/collection.json that names one, default world."""
    records = collection if isinstance(collection, list) else [collection]
    frames = [r["env_frame"] for r in records if isinstance(r, dict) and "env_frame" in r]
    return frames[-1] if frames else "world"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--robot_base", type=float, nargs=3, required=True, help="robot base position in the env frame")
    args = ap.parse_args()
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")
    collection_path = args.src / "meta" / "collection.json"
    collection = json.loads(collection_path.read_text()) if collection_path.exists() else []
    if dataset_env_frame(collection) != "world":
        raise SystemExit(f"{args.src} is already in the {dataset_env_frame(collection)} frame")
    shutil.copytree(args.src, args.dst)

    info = json.loads((args.dst / "meta" / "info.json").read_text())
    dim = info["features"][KEY]["shape"][0]
    offset = np.tile(np.asarray(args.robot_base, dtype=np.float64), dim // 3)

    for f in sorted((args.dst / "data").rglob("*.parquet")):
        pq.write_table(shift_list_column(pq.read_table(f), KEY, offset), f)
    for f in sorted((args.dst / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        for s in SHIFTED_STATS:
            name = f"stats/{KEY}/{s}"
            if name in t.column_names:
                t = shift_list_column(t, name, offset)
        pq.write_table(t, f)
    stats_path = args.dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    for s in SHIFTED_STATS:
        if s in stats.get(KEY, {}):
            stats[KEY][s] = (np.asarray(stats[KEY][s], dtype=np.float64) - offset).tolist()
    stats_path.write_text(json.dumps(stats, indent=4))

    records = collection if isinstance(collection, list) else [collection]
    records.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "conversion": "convert_env_frame.py",
                    "env_frame": "robot", "robot_base": list(args.robot_base), "converted_from": str(args.src)})
    collection = records
    (args.dst / "meta" / "collection.json").write_text(json.dumps(collection, indent=2))
    print(f"{args.dst}: {KEY} relative to the robot base {args.robot_base}; stats {stats[KEY]['min']} .. {stats[KEY]['max']}")


if __name__ == "__main__":
    main()
