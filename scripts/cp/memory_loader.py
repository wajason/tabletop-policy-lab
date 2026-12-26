"""Batches of a LeRobot dataset from memory instead of worker processes (train_ema.py --in_memory).

LeRobot reads every sample from parquet and video files in Python worker processes. That is slower than the network
when the observations are a few dozen numbers, and it limits image policies to 2-3 steps per second. Here every
numeric column is one tensor on the GPU and a batch is gathered by index; camera frames come from JPEGs in shared
memory (frame_cache.py) and are decoded by threads, a few batches ahead. The contents are the ones LeRobotDataset
returns (same windows, clamped at the episode borders, same *_is_pad masks; tests/test_memory_loader.py compares them
item by item), up to the JPEG compression of the frames; only the order of the random draws differs.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import torch


def color_jitter(images: dict[str, torch.Tensor], strength: float, share: float = 0.8) -> dict[str, torch.Tensor]:
    """Random light on images in [0, 1] of shape (batch, [time,] 3, H, W): brightness, contrast, saturation and colour
    temperature. All cameras and time steps of a sample get the same draw, as one lamp lights them; ``share`` of the
    samples are changed, the others stay as recorded."""
    any_image = next(iter(images.values()))
    n, dev = len(any_image), any_image.device
    draw = (2 * torch.rand(4, n, device=dev) - 1) * strength * (torch.rand(n, device=dev) < share)
    weights = torch.tensor([0.299, 0.587, 0.114], device=dev).view(3, 1, 1)
    out = {}
    for key, x in images.items():
        bright, contrast, colour, warm = (d.view(n, *([1] * (x.dim() - 1))) for d in draw)
        x = x * (1 + bright)
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = mean + (x - mean) * (1 + contrast)
        grey = (x * weights).sum(dim=-3, keepdim=True)
        x = grey + (x - grey) * (1 + colour)
        channel = torch.tensor([0.5, 0.0, -0.5], device=dev).view(3, 1, 1)  # warmer light: more red, less blue
        out[key] = (x * (1 + warm * channel)).clamp_(0, 1)
    return out


class MemoryLoader:
    """Iterable over shuffled batches; takes the arguments lerobot_train.py passes to torch's DataLoader."""

    def __init__(self, dataset, batch_size: int, sampler=None, shuffle: bool = False, drop_last: bool = False,
                 device: str | torch.device = "cuda", ahead: int = 4, threads: int = 8, jitter: float = 0.0, **_ignored) -> None:
        if dataset.meta.image_keys:
            raise ValueError("MemoryLoader reads camera frames from videos, not from image files")
        if dataset.episodes is not None:
            raise ValueError("MemoryLoader expects the whole dataset (dataset.episodes is None)")
        self.batch_size, self.drop_last, self.jitter = batch_size, drop_last, jitter
        self.shuffle = shuffle or bool(getattr(sampler, "shuffle", False))
        self.device = torch.device(device)
        table = dataset.hf_dataset.with_format("numpy")[:]
        self.columns = {}
        for key, feature in dataset.meta.features.items():
            if key in dataset.meta.video_keys:
                continue
            col = np.asarray(table[key] if not isinstance(table[key], list) else np.stack(table[key]))
            shape = tuple(feature["shape"])
            col = col.reshape(len(col), *(() if shape == (1,) else shape))
            self.columns[key] = torch.from_numpy(np.ascontiguousarray(col)).to(self.device)
        self.n = len(dataset.hf_dataset)
        episode = self.columns["episode_index"].long()
        first = torch.as_tensor(np.asarray(dataset.meta.episodes["dataset_from_index"]), device=self.device).long()
        last = torch.as_tensor(np.asarray(dataset.meta.episodes["dataset_to_index"]), device=self.device).long() - 1
        self.first, self.last = first[episode], last[episode]  # per frame: the borders of its episode
        self.indices = (torch.as_tensor(sampler.indices, dtype=torch.long) if sampler is not None else torch.arange(self.n)).to(self.device)
        self.deltas = {k: torch.as_tensor(v, dtype=torch.long, device=self.device) for k, v in (dataset.delta_indices or {}).items()}
        self.task_names = {int(row.task_index): name for name, row in dataset.meta.tasks.iterrows()}
        self.ahead, self.frames = ahead, None
        self.camera_shapes = {k: tuple(dataset.meta.features[k]["shape"]) for k in dataset.meta.video_keys}
        if self.camera_shapes:
            from frame_cache import FrameCache

            self.frames = FrameCache(dataset.root, threads=threads)

    def __len__(self) -> int:
        full, rest = divmod(len(self.indices), self.batch_size)
        return full + int(rest > 0 and not self.drop_last)

    def gather(self, idx: torch.Tensor) -> dict:
        """The batch of the given frame indices, as torch's default collate would stack dataset[i]."""
        return self._finish(*self._read(idx))

    def _read(self, idx: torch.Tensor) -> tuple[dict, dict]:
        """A batch without its camera images, and the images as bytes in main memory (batches prepared ahead wait like this:
        as float images on the GPU, 32 samples of two cameras would take 236 MB each)."""
        batch, waiting = {}, {}
        for key, col in self.columns.items():
            if key in self.deltas:
                want = idx.unsqueeze(1) + self.deltas[key]
                lo, hi = self.first[idx].unsqueeze(1), self.last[idx].unsqueeze(1)
                batch[key] = col[torch.minimum(torch.maximum(want, lo), hi)]
                batch[f"{key}_is_pad"] = (want < lo) | (want > hi)
            else:
                batch[key] = col[idx]
        for key, shape in self.camera_shapes.items():
            want = idx.unsqueeze(1) + self.deltas.get(key, torch.zeros(1, dtype=torch.long, device=self.device))
            lo, hi = self.first[idx].unsqueeze(1), self.last[idx].unsqueeze(1)
            at = torch.minimum(torch.maximum(want, lo), hi)
            buf = torch.empty((at.numel(), *shape), dtype=torch.uint8, pin_memory=self.device.type == "cuda")
            self.frames.get(key, at.flatten().cpu().numpy(), buf.numpy())
            waiting[key] = buf.view(*at.shape, *shape)
            if key in self.deltas:
                batch[f"{key}_is_pad"] = (want < lo) | (want > hi)
        batch["task"] = [self.task_names[t] for t in batch["task_index"].tolist()]
        return batch, waiting

    def _finish(self, batch: dict, waiting: dict) -> dict:
        for key, buf in waiting.items():
            img = buf.to(self.device, non_blocking=True).movedim(-1, -3).float().div_(255.0)
            batch[key] = img[:, 0] if img.shape[1] == 1 else img  # LeRobot squeezes a single frame's time axis
        if self.jitter:
            cameras = [k for k in batch if k.startswith("observation.images.") and not k.endswith("_is_pad")]
            batch |= color_jitter({k: batch[k] for k in cameras}, self.jitter)
        return batch

    def __iter__(self):
        order = self.indices[torch.randperm(len(self.indices)).to(self.device)] if self.shuffle else self.indices
        parts = (order[k * self.batch_size : (k + 1) * self.batch_size] for k in range(len(self)))
        yield from (self._prefetched(parts) if self.frames is not None else map(self.gather, parts))

    def _prefetched(self, parts):
        """Prepare ``ahead`` batches in a background thread while the network works on the current one."""
        ready: queue.Queue = queue.Queue(self.ahead)
        stop = threading.Event()

        def work() -> None:
            try:
                for part in parts:
                    if stop.is_set():
                        return
                    ready.put(self._read(part))
                ready.put(None)
            except BaseException as e:  # noqa: BLE001 - handed to the training loop
                ready.put(e)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while (item := ready.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield self._finish(*item)
        finally:
            stop.set()
            while thread.is_alive():  # unblock a full queue
                try:
                    ready.get_nowait()
                except queue.Empty:
                    thread.join(0.05)


def patch_dataloader(jitter: float = 0.0) -> None:
    """Make ``torch.utils.data.DataLoader(...)`` return a MemoryLoader (lerobot_train.py builds only this one)."""
    base = torch.utils.data.DataLoader

    class DataLoader(base):  # a class, so that accelerate's isinstance checks keep working
        def __new__(cls, dataset, *args, **kwargs):
            return MemoryLoader(dataset, *args, jitter=jitter, **kwargs)

    torch.utils.data.DataLoader = DataLoader
