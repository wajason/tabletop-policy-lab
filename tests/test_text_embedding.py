"""add_text_embedding.py on an image dataset: a new input column with the embedding of each frame's text, videos linked."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
pytest.importorskip("lerobot")
import add_text_embedding  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

KEY = add_text_embedding.KEY
VECTORS = {"pick a": np.arange(4, dtype=np.float32), "pick b": -np.arange(4, dtype=np.float32)}


class Encoder:
    dim, scale = 4, 2.0

    def __init__(self, *args, clauses=1) -> None:
        pass

    def encode(self, texts):
        return np.stack([VECTORS[t] for t in texts])

    def config(self):
        return {"model": "stub", "dim": 4, "scale": 2.0}


@pytest.mark.parametrize("low_dim", [False, True])
def test_embedding_column(tmp_path, monkeypatch, low_dim):
    features = {"observation.state": {"dtype": "float32", "shape": (3,), "names": None}, "action": {"dtype": "float32", "shape": (2,), "names": None}}
    if low_dim:
        features[KEY] = {"dtype": "float32", "shape": (2,), "names": None}
    else:
        features["observation.images.front"] = {"dtype": "video", "shape": (64, 64, 3), "names": ["height", "width", "channels"]}
    src, dst = tmp_path / "src", tmp_path / "dst"
    ds = LeRobotDataset.create("local/src", fps=60, features=features, root=src, use_videos=not low_dim)
    rng = np.random.default_rng(0)
    for ep, length in enumerate((12, 9, 15)):
        for _ in range(length):
            frame = {k: rng.normal(size=v["shape"]).astype(np.float32) for k, v in features.items() if v["dtype"] == "float32"}
            if not low_dim:
                frame["observation.images.front"] = np.full((64, 64, 3), 40 * (ep + 1), np.uint8)
            ds.add_frame(frame | {"task": f"pick {'ab'[ep % 2]}"})
        ds.save_episode()
    ds.finalize()
    (src / "meta" / "collection.json").write_text("[]")
    monkeypatch.setattr(add_text_embedding, "TextEncoder", Encoder)
    monkeypatch.setattr(sys, "argv", ["x", str(src), str(dst)])
    add_text_embedding.main()

    old, new = (LeRobotDataset(f"local/{r.name}", root=r) for r in (src, dst))
    assert len(old) == len(new) == 36
    for i in range(0, 36, 5):
        a, b = old[i], new[i]
        assert b["task"] == a["task"] and torch.equal(a["observation.state"], b["observation.state"])
        assert torch.equal(b[KEY][-4:], torch.from_numpy(VECTORS[a["task"]]))
        if low_dim:
            assert torch.equal(b[KEY][:2], a[KEY])
        else:
            assert torch.equal(a["observation.images.front"], b["observation.images.front"]) and b[KEY].shape == (4,)
    z = np.load(dst / "meta" / "text_embedding.npz")
    assert {str(t): v.tolist() for t, v in zip(z["texts"], z["vectors"])} == {t: v.tolist() for t, v in VECTORS.items()}
    assert json.loads((dst / "meta" / "stats.json").read_text())[KEY]["max"][-1] == 3.0
    for f in (src / "videos").rglob("*.mp4") if not low_dim else []:
        assert f.stat().st_ino == (dst / f.relative_to(src)).stat().st_ino  # linked, not copied
