"""Extract training curves from lerobot-train logs (works without Weights & Biases).

lerobot-train prints one line per --log_freq steps, e.g.
    INFO ... ot_train.py:435 step:100 smpl:6K ep:9 epch:0.33 loss:0.801 grdn:3.974 lr:1.0e-05 updt_s:0.080 data_s:0.059
This script turns those lines into a CSV and, with --fig, plots loss (log scale) against steps for one
or more runs.

Usage: uv run --no-sync python scripts/cp/parse_train_log.py LOG [LOG ...] [--labels a b] [--csv-dir D] [--fig out.png]
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

PAT = re.compile(r"step:(\S+) smpl:\S+ ep:\S+ epch:(\S+) loss:(\S+) grdn:(\S+) lr:(\S+) updt_s:(\S+) data_s:(\S+)")


def _num(tok: str) -> float:
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}
    return float(tok[:-1]) * mult[tok[-1]] if tok[-1] in mult else float(tok)


def parse(path: Path) -> list[dict]:
    text = path.read_text(errors="replace").replace("\r", "\n")
    rows = []
    for m in PAT.finditer(text):
        step, epoch, loss, grad, lr, upd, data = m.groups()
        rows.append({"step": int(_num(step)), "epoch": float(epoch), "loss": float(loss), "grad_norm": float(grad),
                     "lr": float(lr), "update_s": float(upd), "data_s": float(data)})
    # a resumed run (log of the first part followed by the resume log) repeats the steps after its checkpoint:
    # keep the later value of each step
    return sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--csv-dir", type=Path, default=None)
    ap.add_argument("--fig", type=Path, default=None)
    args = ap.parse_args()
    labels = args.labels or [p.stem for p in args.logs]
    runs = {}
    for label, path in zip(labels, args.logs):
        rows = parse(path)
        runs[label] = rows
        if rows:
            last = rows[-1]
            print(f"{label}: {len(rows)} points, last step {last['step']}, loss {last['loss']:.4f}, "
                  f"{1 / (last['update_s'] + last['data_s']):.1f} steps/s")
        if args.csv_dir and rows:
            args.csv_dir.mkdir(parents=True, exist_ok=True)
            with open(args.csv_dir / f"{label}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    if args.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.6))
        for label, rows in runs.items():
            ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], label=label, lw=1.2)
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_ylabel("training loss")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        args.fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.fig, dpi=150)
        print(f"figure: {args.fig}")


if __name__ == "__main__":
    main()
