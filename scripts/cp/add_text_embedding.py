"""Copy a dataset with a frozen sentence embedding of each frame's task text appended to
observation.environment_state (language-conditioned policy; see text_embed.py).

The frames, the per-episode statistics and meta/stats.json of observation.environment_state are
rewritten (its shape grows by the embedding size); everything else is unchanged, so a policy trained on
the copy differs from one trained on the original only in this input. An image dataset has no such column;
it gets one that holds the embedding alone, and its videos are linked, not copied. The encoder is recorded in
meta/collection.json, from which rollout_lowdim.py builds the same input at evaluation; the embedding of every
text is also written to meta/text_embedding.npz, which experiments/image/train.sh puts into the checkpoint for
rollout_traced.py.

Usage: uv run --no-sync python scripts/cp/add_text_embedding.py SRC_ROOT DST_ROOT [--model M] [--scale S] [--clauses 2]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_embed import DEFAULT_MODEL, TextEncoder  # noqa: E402

KEY = "observation.environment_state"
QUANTILES = {"q01": 1, "q10": 10, "q50": 50, "q90": 90, "q99": 99}


def stats_of(values: np.ndarray) -> dict[str, np.ndarray]:
    out = {"min": values.min(0), "max": values.max(0), "mean": values.mean(0), "std": values.std(0),
           "count": np.array([len(values)])}
    for name, q in QUANTILES.items():
        out[name] = np.percentile(values, q, axis=0)
    return out


def task_texts(root: Path) -> dict[int, str]:
    t = pq.read_table(root / "meta" / "tasks.parquet").to_pandas()
    if "task" in t.columns:
        return {int(i): str(s) for i, s in zip(t["task_index"], t["task"])}
    return {int(i): str(s) for i, s in zip(t["task_index"], t.index)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--scale", type=float, default=1.0, help="factor on the unit vector")
    ap.add_argument("--clauses", type=int, default=1, help='2: encode the parts before and after ", then " on their own')
    args = ap.parse_args()
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")
    collection_path = args.src / "meta" / "collection.json"
    records = json.loads(collection_path.read_text()) if collection_path.exists() else []
    records = records if isinstance(records, list) else [records]
    if any(isinstance(r, dict) and "text_embedding" in r for r in records):
        raise SystemExit(f"{args.src} already has a text embedding")
    encoder = TextEncoder(args.model, args.scale, clauses=args.clauses)
    texts = task_texts(args.src)
    emb = {i: encoder.encode([t])[0] for i, t in texts.items()}
    print(f"{len(texts)} task texts, embedding dim {encoder.dim}, scale {encoder.scale:.3f}")
    shutil.copytree(args.src, args.dst, ignore=lambda d, names: ["videos"] if Path(d) == args.src else [])
    if (args.src / "videos").exists():
        shutil.copytree(args.src / "videos", args.dst / "videos", copy_function=os.link)
    order = sorted(texts)
    np.savez(args.dst / "meta" / "text_embedding.npz", texts=np.array([texts[i] for i in order]), vectors=np.stack([emb[i] for i in order]))

    info_path = args.dst / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    has_state = KEY in info["features"]
    if not has_state:
        info["features"][KEY] = {"dtype": "float32", "shape": [0], "names": None}
    old_dim = info["features"][KEY]["shape"][0]
    info["features"][KEY]["shape"] = [old_dim + encoder.dim]
    if info["features"][KEY].get("names"):
        info["features"][KEY]["names"] = list(info["features"][KEY]["names"]) + [f"text_{k}" for k in range(encoder.dim)]
    info_path.write_text(json.dumps(info, indent=4))

    per_episode: dict[int, list[np.ndarray]] = {}
    all_values = []
    for f in sorted((args.dst / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        state = (np.asarray(t.column(KEY).combine_chunks().flatten().to_numpy(zero_copy_only=False), np.float32).reshape(t.num_rows, old_dim)
                 if has_state else np.zeros((t.num_rows, 0), np.float32))
        text = np.stack([emb[int(i)] for i in t.column("task_index").to_numpy()])
        new = np.concatenate([state, text], axis=1).astype(np.float32)
        arr = pa.FixedSizeListArray.from_arrays(pa.array(new.reshape(-1), type=pa.float32()), new.shape[1])
        pq.write_table(t.set_column(t.column_names.index(KEY), KEY, arr) if has_state else t.append_column(KEY, arr), f)
        for ep in np.unique(t.column("episode_index").to_numpy()):
            per_episode.setdefault(int(ep), []).append(new[t.column("episode_index").to_numpy() == ep])
        all_values.append(new)

    for f in sorted((args.dst / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        eps = t.column("episode_index").to_numpy()
        for name in ("min", "max", "mean", "std", "count", *QUANTILES):
            col, like = f"stats/{KEY}/{name}", f"stats/observation.state/{name}"
            if (col if has_state else like) not in t.column_names:
                continue
            rows = []
            for ep in eps:
                s = stats_of(np.concatenate(per_episode[int(ep)]))[name]
                rows.append(s.astype(np.float64 if name != "count" else np.int64).tolist())
            typ = t.schema.field(col if has_state else like).type
            value_type = typ.value_type if hasattr(typ, "value_type") else pa.float64()
            new_col = pa.array(rows, type=pa.list_(value_type))
            t = t.set_column(t.column_names.index(col), col, new_col) if has_state else t.append_column(col, new_col)
        pq.write_table(t, f)

    stats_path = args.dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    g = stats_of(np.concatenate(all_values))
    stats[KEY] = {k: v.tolist() for k, v in g.items()}
    stats_path.write_text(json.dumps(stats, indent=4))

    records.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "conversion": "add_text_embedding.py",
                    "text_embedding": encoder.config(), "env_state_dim_before": old_dim, "converted_from": str(args.src)})
    (args.dst / "meta" / "collection.json").write_text(json.dumps(records, indent=2))
    print(f"{args.dst}: {KEY} {old_dim} -> {old_dim + encoder.dim}")


if __name__ == "__main__":
    main()
