"""Crash-safe, resumable recording: a LeRobot dataset written in finalized segments, merged at the end.

A LeRobot dataset is readable only after ``finalize()`` (it closes the parquet files), so a recording that is
killed loses every episode. ``SegmentedDataset`` writes each round's episodes into a small dataset of its own,
``<root>.parts/seg-NNN``, finalizes it, and only then records it in ``<root>.parts/progress.json`` (written
atomically). That write is the commit point: a kill loses at most the round in progress.

Running the same command again resumes: committed segments are kept, an uncommitted one is deleted, and the
counters (attempts, saved, ...) continue from the last commit. Each start gets its own seed
(``start_seed(base) = base + 1000 * start index``), so a resumed run does not replay the initial states of the
first start; the seeds of all starts are kept in the progress file and in the dataset's collection record.
When the recording ends, ``finish()`` merges the segments into ``<root>`` (LeRobot ``merge_datasets``), checks
the episode count and deletes the parts.

The settings that define the data (task, profile, state machine, input frame, ...) are stored as a
fingerprint; resuming with different settings is refused (pass ``fresh=True`` to start over).

Usage (see record_lowdim.py, record_dagger.py):
    seg = SegmentedDataset(root, repo_id, features, fingerprint, fps=60, robot_type=..., use_videos=False)
    env_cfg.seed = seg.start_seed(args.seed)
    attempts = seg.counters.get("attempts", 0) ...
    for each round:
        for each successful episode: seg.save_episode(frames)
        seg.commit(attempts=..., saved=...)
    seg.finish()
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path


def skip_empty_embedding() -> None:
    """(As simulator/utils/streaming_buffers.py.) Make LeRobot skip its per-row "embed images" pass for datasets without image columns.

    save_episode() maps every row through datasets.table.embed_table_storage (about 480 rows/s, 2-3 s per episode)
    even when the only camera data is in videos; without Image or Audio columns that pass returns the table
    unchanged. During recording it would block the simulation for every environment.
    """
    import datasets
    import lerobot.datasets.lerobot_dataset as ld

    if getattr(ld.embed_images, "_skips_empty", False):
        return
    original = ld.embed_images

    def embed_images(dataset):
        kinds = (datasets.Image, datasets.Audio)
        if any(isinstance(f, kinds) for f in dataset.features.values()):
            return original(dataset)
        return dataset

    embed_images._skips_empty = True
    ld.embed_images = embed_images


class SegmentedDataset:
    def __init__(self, root: Path, repo_id: str, features: dict, fingerprint: dict, fresh: bool = False,
                 **create_kwargs) -> None:
        self.root = Path(root)
        self.repo_id = repo_id
        self.features = features
        self.create_kwargs = create_kwargs
        self.parts = self.root.parent / f"{self.root.name}.parts"
        self.progress_path = self.parts / "progress.json"
        fingerprint = json.loads(json.dumps(fingerprint))  # normalize (tuples -> lists) for the comparison
        if fresh and self.parts.exists():
            shutil.rmtree(self.parts)
        if self.root.exists():
            raise FileExistsError(f"{self.root} exists (a finished recording); delete it to record again")
        if self.progress_path.exists():
            self.progress = json.loads(self.progress_path.read_text())
            if self.progress["fingerprint"] != fingerprint:
                diff = {k: (self.progress["fingerprint"].get(k), fingerprint.get(k))
                        for k in set(self.progress["fingerprint"]) | set(fingerprint)
                        if self.progress["fingerprint"].get(k) != fingerprint.get(k)}
                raise SystemExit(f"{self.parts}: an unfinished recording with other settings {diff}; "
                                 "resume it with the same settings, or start over (--fresh)")
        else:
            self.parts.mkdir(parents=True, exist_ok=True)
            self.progress = {"fingerprint": fingerprint, "segments": [], "starts": [], "counters": {}}
        committed = {s["dir"] for s in self.progress["segments"]}
        for d in self.parts.glob("seg-*"):
            if d.name not in committed:  # written by a run that was stopped before its commit
                shutil.rmtree(d)
        self.start_index = len(self.progress["starts"])
        self._ds = None
        self._seg_dir = None
        self._seg_episodes = 0

    @property
    def counters(self) -> dict:
        return self.progress["counters"]

    @property
    def resumed(self) -> bool:
        return self.start_index > 0

    def start_seed(self, base: int) -> int:
        """The seed of this start (recorded in the progress file)."""
        seed = base + 1000 * self.start_index
        self.progress["starts"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed,
                                        "counters_at_start": json.loads(json.dumps(self.counters))})
        self._write()
        return seed

    def save_episode(self, frames: list[dict]) -> None:
        if self._ds is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            skip_empty_embedding()
            self._seg_dir = f"seg-{len(self.progress['segments']):03d}"
            d = self.parts / self._seg_dir
            if d.exists():
                shutil.rmtree(d)
            self._ds = LeRobotDataset.create(repo_id=f"{self.repo_id}__{self._seg_dir}", root=d, features=self.features,
                                             **self.create_kwargs)
        for fr in frames:
            self._ds.add_frame(fr)
        self._ds.save_episode()
        self._seg_episodes += 1

    def commit(self, **counters) -> None:
        """End of a round: finalize the open segment, then record it with the counters (the commit point)."""
        if self._ds is not None:
            self._ds.finalize()
            self.progress["segments"].append({"dir": self._seg_dir, "episodes": self._seg_episodes,
                                              "start": self.start_index})
            self._ds = None
            self._seg_episodes = 0
        self.progress["counters"] = json.loads(json.dumps(counters))
        self._write()

    def _write(self) -> None:
        tmp = self.progress_path.with_name(self.progress_path.name + ".tmp")
        tmp.write_text(json.dumps(self.progress, indent=1))
        os.replace(tmp, self.progress_path)

    def record(self) -> dict:
        """What to keep in the dataset's collection record."""
        return {"segments": len(self.progress["segments"]), "starts": self.progress["starts"]}

    def finish(self, keep_parts: bool = False) -> int:
        """Merge the committed segments into root; returns the number of episodes."""
        if self._ds is not None:
            raise RuntimeError("commit() the last round before finish()")
        segs = self.progress["segments"]
        if not segs:
            raise SystemExit(f"{self.parts}: no episode was saved")
        from lerobot.datasets.dataset_tools import merge_datasets
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        sets = [LeRobotDataset(f"{self.repo_id}__{s['dir']}", root=self.parts / s["dir"]) for s in segs]
        merged = merge_datasets(sets, output_repo_id=self.repo_id, output_dir=self.root)
        expected = sum(s["episodes"] for s in segs)
        if merged.num_episodes != expected:
            raise RuntimeError(f"merged {merged.num_episodes} episodes, expected {expected}; parts kept in {self.parts}")
        if not keep_parts:
            shutil.rmtree(self.parts)
        return merged.num_episodes
