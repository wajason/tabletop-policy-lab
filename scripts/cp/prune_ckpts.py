"""Keep the disk use of a LeRobot training run small.

Each checkpoint of the low-dim Diffusion Policy is 2.8 GB, of which 1.9 GB is the Adam state. Intermediate
checkpoints are not useful under the cosine learning-rate schedule (the r2 checkpoint ablation: 0% at 10k and
20k), and the Adam state is only needed to resume an unfinished run. This script

    * deletes every numbered checkpoint older than the one `checkpoints/last` points to (the symlink is moved
      only after a checkpoint is completely written, so the newest complete checkpoint always survives);
    * with --final, also deletes the Adam state and, for train_ema.py, the weights without averaging of that last
      checkpoint (call it after training has finished; the averaged weights that are evaluated stay).

Steps listed with --keep are never deleted. Usage:
    python scripts/cp/prune_ckpts.py outputs/train/<job> [--final] [--keep 020000 ...]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def prune(run: Path, final: bool = False, keep: tuple[str, ...] = ()) -> int:
    ck = run / "checkpoints"
    last = ck / "last"
    if not last.is_symlink():
        return 0
    current = last.resolve().name
    freed = 0
    for d in sorted(ck.iterdir()):
        if d.is_symlink() or not d.is_dir() or not d.name.isdigit():
            continue
        if int(d.name) < int(current) and d.name not in keep:
            freed += _size(d)
            shutil.rmtree(d, ignore_errors=True)
    if final:
        for name in ("optimizer_state.safetensors", "raw_model.safetensors"):
            f = last.resolve() / "training_state" / name
            if f.exists():
                freed += f.stat().st_size
                f.unlink()
    return freed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--keep", nargs="*", default=[])
    args = ap.parse_args()
    for run in args.runs:
        freed = prune(run, args.final, tuple(args.keep))
        print(f"{run}: freed {freed / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
