"""Auxiliary supervision for image policies: find the objects in the camera images.

The policy network must find thin pieces of cutlery in two 640 x 480 images, but its only training signal is the action
loss. The recorded datasets also contain the true object positions (columns ``object_position.<name>``, never a
policy input). During training, two small heads read them off the image features that condition the policy, and their
error is added to the loss:

    front camera   the position of every object in the scene, each axis divided by its standard deviation;
    wrist camera   the point of the image at which every object appears (wrist_view.py: forward kinematics of the
                   recorded joint positions), for the objects that are in view, divided by VIEW_STD.

    loss = policy loss + weight * (mean squared error of the front head + mean squared error of the wrist head)

The front camera looks at the table from a low angle (its rays meet the table at about 15 degrees), so it says roughly
where a piece lies; the wrist camera sees the piece from above with 0.4 mm per pixel at the hover height.

The heads are not part of the policy: the saved checkpoint has the standard LeRobot format and scripts/rollout.py loads
it unchanged; at test time nothing but the images is used. The heads' weights go to training_state/aux_head.safetensors,
so that their errors can be reported on held-out episodes (what do the encoders know about the scene?).

Used by train_ema.py --aux_position=<weight>. Supports Diffusion Policy (shared or separate encoders) and ACT.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from wrist_view import FOCAL, ROBOT_BASE, wrist_image_points

FRONT, WRIST = "observation.images.front", "observation.images.wrist"
STATE = "observation.state"
PREFIX = "object_position."
VIEW_STD = 0.4  # spread of the objects' image coordinates ([-1, 1] over the image) while they are in view


class _Keypoints(nn.Module):
    """Feature map -> expected image coordinates of a few learned keypoints (for ACT, whose features are a map)."""

    def __init__(self, channels: int, points: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, points, 1)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        p = self.conv(x).flatten(2).softmax(dim=-1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        return torch.cat([(p * xs.flatten()).sum(-1), (p * ys.flatten()).sum(-1)], dim=1)


class AuxPosition:
    def __init__(self, policy: nn.Module, meta, weight: float, lr: float = 1e-3) -> None:
        self.weight, self.policy = weight, policy
        self.keys = sorted(k for k in meta.features if k.startswith(PREFIX))
        if not self.keys:
            raise ValueError(f"the dataset has no {PREFIX}<name> columns")
        self.names = [k.removeprefix(PREFIX) for k in self.keys]
        self.cameras = list(policy.config.image_features)
        device = next(policy.parameters()).device
        stats = [meta.stats[k] for k in self.keys]
        self.mean = torch.cat([torch.as_tensor(s["mean"], dtype=torch.float32).flatten() for s in stats]).to(device)
        # floor of 1 cm: an object that hardly moves must not dominate the loss
        self.std = torch.cat([torch.as_tensor(s["std"], dtype=torch.float32).flatten() for s in stats]).clamp_min(0.01).to(device)
        self.base = ROBOT_BASE.get(self.names[0]) if WRIST in self.cameras else None  # None: front head only
        self.outputs: list[Tensor] = []
        self.targets: Tensor | None = None
        self.view: tuple[Tensor, Tensor, Tensor] | None = None
        self.error: dict[str, Tensor] = {}
        kind = policy.config.type
        if kind == "diffusion":
            enc = policy.diffusion.rgb_encoder
            self.separate = isinstance(enc, nn.ModuleList)
            width = (enc[0] if self.separate else enc).feature_dim
            hooked = list(enc) if self.separate else [enc]
        elif kind == "act":
            self.separate = True
            hooked = [policy.model.backbone]
        else:
            raise ValueError(f"no auxiliary head for {kind}")
        self.kind = kind

        def head(outputs: int) -> nn.Sequential:
            first = [nn.Linear(width, 256)] if kind == "diffusion" else [
                _Keypoints(policy.model.encoder_img_feat_input_proj.in_channels), nn.Linear(64, 256)]
            return nn.Sequential(*first, nn.ReLU(), nn.Linear(256, outputs))

        self.head = nn.ModuleDict({"front": head(len(self.mean))})
        if self.base is not None:
            self.head["wrist"] = head(2 * len(self.keys))
        self.head.to(device)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=1e-4)
        for module in hooked:
            module.register_forward_hook(lambda _m, _i, out: self.outputs.append(out))
        inner = policy.forward

        def forward(batch, *args, **kwargs):
            self.outputs.clear()
            loss, info = inner(batch, *args, **kwargs)
            if not policy.training or self.targets is None:
                return loss, info
            aux = self.loss()
            return loss + self.weight * aux, {**(info or {}), "aux_position": float(aux.detach())}

        policy.forward = forward

    def stash(self, batch: dict) -> None:
        """Remember the true positions of a raw batch (the policy's preprocessor drops unknown columns)."""
        device = self.mean.device
        points = torch.stack([batch[k].to(device).float().flatten(1) for k in self.keys], dim=1)  # (n, objects, 3)
        self.targets = points.flatten(1)
        if self.base is not None:
            q = batch[STATE].to(device).float()
            q = q[:, -1] if q.dim() == 3 else q  # the current observation step
            self.view = wrist_image_points(q, points, self.base)

    def features(self, camera: str) -> Tensor:
        """The encoder output for one camera at the current observation step."""
        n, c = len(self.targets), self.cameras.index(camera)
        if self.kind == "act":
            return self.outputs[c]["feature_map"]
        if self.separate:
            return self.outputs[c].view(n, -1, self.outputs[c].shape[-1])[:, -1]
        out = self.outputs[0]
        return out.view(n, -1, len(self.cameras), out.shape[-1])[:, -1, c]  # (batch, observation step, camera)

    def loss(self) -> Tensor:
        pred = self.head["front"](self.features(FRONT).float())
        want = (self.targets - self.mean) / self.std
        off = ((pred.detach() - want) * self.std * 100.0).view(len(pred), len(self.keys), -1)
        self.error = {"front": torch.linalg.norm(off[..., :2], dim=-1).mean(dim=0)}  # cm, horizontal, per object
        total = torch.nn.functional.mse_loss(pred, want)
        if self.base is None:
            return total
        uv, depth, seen = self.view
        pred = self.head["wrist"](self.features(WRIST).float()).view(uv.shape)
        w = seen.to(pred.dtype)
        total = total + ((pred - uv / VIEW_STD).square().mean(dim=-1) * w).sum() / w.sum().clamp_min(1.0)
        cm = torch.linalg.norm((pred.detach() * VIEW_STD - uv) * uv.new_tensor([1.0, 0.75]), dim=-1) * depth / FOCAL * 100.0
        self.error["wrist"] = (cm * w).sum(dim=0) / w.sum(dim=0).clamp_min(1.0)  # cm on the table, objects in view
        return total

    def step(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad()

    def describe(self) -> str:
        parts = [f"{cam} " + ", ".join(f"{n} {e:.2f}" for n, e in zip(self.names, err.tolist())) for cam, err in self.error.items()]
        return "aux error (cm, last batch): " + "; ".join(parts) if parts else ""
