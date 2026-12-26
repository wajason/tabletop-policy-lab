"""The in-memory batches equal the ones LeRobotDataset gives, including the windows at the episode borders."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
pytest.importorskip("lerobot")
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from memory_loader import MemoryLoader, color_jitter  # noqa: E402

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (3,), "names": None},
    "observation.environment_state": {"dtype": "float32", "shape": (2,), "names": None},
    "action": {"dtype": "float32", "shape": (2,), "names": None},
}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds") / "d"
    ds = LeRobotDataset.create("local/d", fps=60, features=FEATURES, root=root, use_videos=False)
    rng = np.random.default_rng(0)
    for ep, length in enumerate((25, 7, 40)):
        for _ in range(length):
            ds.add_frame({k: rng.normal(size=v["shape"]).astype(np.float32) for k, v in FEATURES.items()} | {"task": f"task {ep % 2}"})
        ds.save_episode()
    ds.finalize()
    deltas = {"observation.state": [-1 / 60, 0.0], "observation.environment_state": [-1 / 60, 0.0], "action": [i / 60 for i in range(-1, 15)]}
    return LeRobotDataset("local/d", root=root, delta_timestamps=deltas)


def test_same_items(dataset):
    loader = MemoryLoader(dataset, batch_size=8, device="cpu")
    batch = loader.gather(torch.arange(len(dataset)))
    for i in range(len(dataset)):
        item = dataset[i]
        assert set(item) == set(batch)
        for key, value in item.items():
            if key == "task":
                assert batch[key][i] == value
            else:
                assert batch[key][i].dtype == value.dtype, key
                assert torch.equal(batch[key][i], value), (key, i)


def test_epoch_covers_every_index_once(dataset):
    class Sampler:
        indices, shuffle = list(range(3, 60)), True

    loader = MemoryLoader(dataset, batch_size=8, sampler=Sampler(), device="cpu")
    seen = torch.cat([b["index"] for b in loader]).tolist()
    assert len(loader) == 8 and sorted(seen) == Sampler.indices and seen != Sampler.indices


H, W = 192, 256


def _picture(ep: int, t: int, cam: int) -> np.ndarray:
    """An image that identifies its episode, frame and camera: 64 x 64 blocks coding the bits of a number."""
    code = (ep * 64 + t) * 2 + cam
    bits = np.array([(code >> k) & 1 for k in range(12)], dtype=np.uint8).reshape(3, 4)
    img = np.kron(bits, np.ones((64, 64), dtype=np.uint8)) * 200 + 25
    return np.repeat(img[:, :, None], 3, axis=2)


def _code(img: torch.Tensor) -> int:
    means = img.mean(dim=0).reshape(3, 64, 4, 64).mean(dim=(1, 3)).flatten()
    return sum(1 << k for k, m in enumerate(means.tolist()) if m > 0.5)


@pytest.fixture(scope="module")
def camera_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("cam") / "c"
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        **{f"observation.images.{c}": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]} for c in ("front", "wrist")},
    }
    ds = LeRobotDataset.create("local/c", fps=60, features=features, root=root, use_videos=True)
    for ep, length in enumerate((20, 9, 33)):
        for t in range(length):
            ds.add_frame({"observation.state": np.full(3, t, np.float32), "action": np.full(2, ep, np.float32), "task": "t",
                          "observation.images.front": _picture(ep, t, 0), "observation.images.wrist": _picture(ep, t, 1)})
        ds.save_episode()
    ds.finalize()
    return root


@pytest.mark.parametrize("steps", [None, [0.0], [-1 / 60, 0.0]])
def test_camera_frames(camera_dataset, steps, tmp_path, monkeypatch):
    import frame_cache

    monkeypatch.setattr(frame_cache, "CACHE_ROOT", tmp_path)
    deltas = {"action": [i / 60 for i in range(4)]}
    if steps:
        deltas |= {k: steps for k in ("observation.state", "observation.images.front", "observation.images.wrist")}
    ds = LeRobotDataset("local/c", root=camera_dataset, delta_timestamps=deltas)
    loader = MemoryLoader(ds, batch_size=7, device="cpu", shuffle=True)
    seen = []
    for batch in loader:  # through the prefetching iterator
        for i, index in enumerate(batch["index"].tolist()):
            item = ds[index]
            assert set(item) == set(batch)
            for key, value in item.items():
                if key == "task":
                    assert batch[key][i] == value
                elif "images" in key and not key.endswith("_is_pad"):
                    assert batch[key][i].shape == value.shape and batch[key][i].dtype == value.dtype
                    for a, b in zip(batch[key][i].reshape(-1, 3, H, W), value.reshape(-1, 3, H, W)):
                        assert _code(a) == _code(b)
                        assert float((a - b).abs().mean()) < 0.03
                else:
                    assert torch.equal(batch[key][i], value), key
            t, ep = int(item["frame_index"]), int(item["episode_index"])
            last = batch["observation.images.wrist"][i].reshape(-1, 3, H, W)[-1]
            assert _code(last) == (ep * 64 + t) * 2 + 1
            seen.append(index)
    assert sorted(seen) == list(range(len(ds)))


def test_stopping_early_ends_the_background_thread(camera_dataset, tmp_path, monkeypatch):
    import threading

    import frame_cache

    monkeypatch.setattr(frame_cache, "CACHE_ROOT", tmp_path)
    ds = LeRobotDataset("local/c", root=camera_dataset)
    before = threading.active_count()
    it = iter(MemoryLoader(ds, batch_size=2, device="cpu", shuffle=True, threads=1))
    next(it)
    it.close()
    assert threading.active_count() <= before + 1  # only the decoder pool's idle thread may remain


def test_color_jitter_changes_the_light_and_nothing_else():
    torch.manual_seed(0)
    x = torch.rand(6, 3, 8, 8) * 0.5 + 0.25
    images = {"front": x, "wrist": x[:, None].repeat(1, 2, 1, 1, 1)}
    same = color_jitter(images, 0.0)
    assert torch.allclose(same["front"], x, atol=1e-6) and torch.allclose(same["wrist"], images["wrist"], atol=1e-6)
    out = color_jitter(images, 0.3, share=1.0)
    assert out["front"].shape == x.shape and out["wrist"].shape == (6, 2, 3, 8, 8)
    assert torch.allclose(out["wrist"][:, 0], out["front"], atol=1e-6)  # one draw per sample, for all cameras and times
    change = (out["front"] - x).abs().mean(dim=(1, 2, 3))
    assert (change > 1e-4).all() and len(change.unique()) == 6  # another draw for every sample
    assert out["front"].min() >= 0 and out["front"].max() <= 1
    unchanged = color_jitter(images, 0.3, share=0.0)["front"]
    assert torch.allclose(unchanged, x, atol=1e-6)
