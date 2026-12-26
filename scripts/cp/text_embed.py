"""Frozen sentence encoder for language-conditioned low-dim policies.

LeRobot's Diffusion Policy has no language input; its global conditioning (FiLM in the U-Net) is built
from observation.state and observation.environment_state. A language-conditioned low-dim policy is
obtained by appending a frozen sentence embedding of the task text to observation.environment_state
(add_text_embedding.py for the dataset; rollout_lowdim.py for evaluation, which reads the encoder from
the dataset's meta/collection.json).

The default encoder is sentence-transformers/all-MiniLM-L6-v2 (384-d, mean pooling, L2-normalized),
loaded from the local Hugging Face cache. ``scale`` multiplies the unit vector. The default is 1:
LeRobot does not normalize the environment state, and with sqrt(dim) (unit spread per dimension) the text outweighed the
block positions in metres: 193 against 253 of 256 validation episodes with the same data and training.

``clauses`` = 2 encodes the parts before and after ", then " on their own and joins the two vectors. One vector for a whole
sentence hardly tells which block comes first: exchanging the two blocks of the ordered task moves it by 0.08 to 0.14, naming
another block in the single pick task by at least 0.56.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEPARATOR = ", then "


def split_clauses(text: str, clauses: int) -> list[str]:
    parts = text.split(SEPARATOR) if clauses > 1 else [text]
    if len(parts) != clauses:
        raise ValueError(f"expected {clauses} clauses separated by {SEPARATOR!r}: {text!r}")
    return parts


class TextEncoder:
    def __init__(self, model: str = DEFAULT_MODEL, scale: float = 1.0, device: str = "cpu", clauses: int = 1):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.model = AutoModel.from_pretrained(model, local_files_only=True).to(device).eval()
        self.device = device
        self.clauses = int(clauses)
        self.dim = int(self.model.config.hidden_size) * self.clauses
        self.scale = float(scale)
        self._cache: dict[str, np.ndarray] = {}

    def _embed(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            batch = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            out = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return (pooled.cpu().numpy() * self.scale).astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        """(len(texts), dim) float32; each distinct text is encoded once."""
        new = sorted({t for t in texts if t not in self._cache})
        if new:
            parts = self._embed([c for t in new for c in split_clauses(t, self.clauses)]).reshape(len(new), self.dim)
            self._cache.update(zip(new, parts))
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def config(self) -> dict:
        return {"model": self.model_name, "dim": self.dim, "scale": self.scale, "pooling": "mean", "normalized": True, "clauses": self.clauses}
