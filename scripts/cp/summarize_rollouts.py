"""Summarize one or more rollout logs (outputs/rollout/*.jsonl) with confidence intervals.

The success rate of N independent episodes is a binomial proportion; the report gives the Wilson
95% interval, which stays inside [0, 1] and behaves well near 0% and 100%. ``aborted`` episodes
have no outcome and are left out, as in ``store.py compare``.

Breakdowns:
  * by reference form of the task text (name / color), from the eval file's phrases;
  * by lighting tercile (intensity, color temperature) of the evaluation ranges;
  * by object position: inside or outside a training dataset's start-position bounding box
    (--dataset), per object and for all objects together.

Usage:
    uv run --no-sync python scripts/cp/summarize_rollouts.py LOG [LOG ...] \
        [--dataset datasets/<HF_USER>/<repo_name>] [--json out.json] [--label NAME]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# Phrases of the color form in the evaluation files (object_references[...]["color"]).
COLOR_PHRASES = ("blue object", "pink object", "orange object", "green object", "red object")
EVAL_INTENSITY = (2500.0, 8000.0)
EVAL_TEMPERATURE = (3000.0, 6500.0)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def fmt(k: int, n: int) -> str:
    if n == 0:
        return "   -    (0 runs)"
    lo, hi = wilson(k, n)
    return f"{k / n:6.1%} [{lo:5.1%}, {hi:5.1%}]  ({k}/{n})"


def read_log(path: Path) -> tuple[dict, list[dict]]:
    header, episodes = {}, []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "header":
            header = rec
        elif rec.get("type") == "episode" and rec.get("status") in ("succeeded", "failed"):
            episodes.append(rec)
    return header, episodes


def form_of(instruction: str | None) -> str:
    if not instruction:
        return "unknown"
    text = instruction.lower()
    return "color" if any(p in text for p in COLOR_PHRASES) else "name"


def tercile(value: float, lo: float, hi: float) -> str:
    if value < lo + (hi - lo) / 3:
        return "low"
    if value < lo + 2 * (hi - lo) / 3:
        return "mid"
    return "high"


def dataset_boxes(dataset: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per object, the min and max xy of the episodes' first recorded positions."""
    import pandas as pd

    files = sorted((dataset / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    first = df.sort_values(["episode_index", "frame_index"]).groupby("episode_index").head(1)
    boxes = {}
    for col in [c for c in df.columns if c.startswith("object_position.")]:
        xy = np.stack(first[col].to_numpy())[:, :2]
        boxes[col.split(".", 1)[1]] = (xy.min(axis=0), xy.max(axis=0))
    return boxes


def summarize(paths: list[Path], dataset: Path | None) -> dict:
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # key -> [successes, runs]
    headers = []
    boxes = dataset_boxes(dataset) if dataset else None

    def add(key: str, ok: bool) -> None:
        groups[key][0] += int(ok)
        groups[key][1] += 1

    for path in paths:
        header, episodes = read_log(path)
        headers.append({"log": str(path), "seed": header.get("seed"), "eval_file": header.get("eval_file"),
                        "checkpoint": header.get("checkpoint"), "runs": len(episodes)})
        for ep in episodes:
            ok = ep["status"] == "succeeded"
            add("all", ok)
            add(f"seed={header.get('seed')}", ok)
            add(f"form={form_of(ep.get('instruction'))}", ok)
            for light, (inten, temp) in ep.get("factors", {}).get("lighting", {}).items():
                add(f"intensity={tercile(inten, *EVAL_INTENSITY)}", ok)
                add(f"temperature={tercile(temp, *EVAL_TEMPERATURE)}", ok)
            if boxes is not None:
                inside_all = True
                for name, pos in ep.get("factors", {}).get("object_position", {}).items():
                    if name not in boxes:
                        continue
                    lo, hi = boxes[name]
                    inside = bool(np.all(np.asarray(pos[:2]) >= lo) and np.all(np.asarray(pos[:2]) <= hi))
                    inside_all &= inside
                    add(f"pos[{name}]={'in' if inside else 'out'}", ok)
                add(f"pos[all]={'in' if inside_all else 'out'}", ok)

    rows = {}
    for key, (k, n) in sorted(groups.items()):
        lo, hi = wilson(k, n)
        rows[key] = {"successes": k, "runs": n, "rate": k / n if n else None, "wilson95": [lo, hi]}
    return {"logs": headers, "groups": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--dataset", type=Path, default=None, help="training dataset, for the position breakdown")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--label", default=None, help="name of this evaluation in the JSON")
    args = ap.parse_args()

    res = summarize(args.logs, args.dataset)
    res["label"] = args.label
    for h in res["logs"]:
        print(f"log {h['log']}  seed={h['seed']}  runs={h['runs']}")
    print()
    order = ["all"] + sorted(k for k in res["groups"] if k != "all")
    for key in order:
        g = res["groups"][key]
        print(f"{key:28s} {fmt(g['successes'], g['runs'])}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
