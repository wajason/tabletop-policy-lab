"""lerobot-train with an exponential moving average (EMA) of the weights.

LeRobot's Diffusion Policy trains without EMA; the original Diffusion Policy evaluates EMA weights (Chi et al.,
2023), because the denoising network's weights jitter from step to step and the average is steadier. This script
runs LeRobot's own training loop unchanged and adds:

  - after every optimizer step, shadow = decay * shadow + (1 - decay) * weights, with the warm-up of the original
    Diffusion Policy: decay = 1 - (1 + step) ** -power, at most 0.9999 (power 0.75; 0.9996 after 40k steps);
  - every saved checkpoint contains the EMA weights as its model (so scripts/rollout.py loads them as usual) and
    the raw weights in training_state/raw_model.safetensors.

Usage: like lerobot-train, plus
    --ema_power=, --ema_max=   the average's warm-up (0.75) and largest decay (0.9999)
    --no_ema                   no average: LeRobot's training with this script's other options, for the pretrained models
    --in_memory                batches from memory instead of worker processes (memory_loader.py, frame_cache.py)
    --jitter=<strength>        image policies: random brightness, contrast, saturation and colour temperature, up to this
                               relative change (needs --in_memory; memory_loader.py: color_jitter)
    --aux_position=<weight>    image policies: also find the objects in the images (aux_position.py)
    --norm_env[=<floor>]       scale the objects' positions (observation.environment_state) to [-1, 1] with the dataset's
                               ranges, as LeRobot does for the joints; without it they enter the network in metres (norm_env.py)
    --compile                  compile the image encoders and the denoising network (same results up to rounding, same
                               checkpoints; about half the time and memory per step for two 432x576 cameras)
    --encoder_parts=<n>        with --compile: run the image encoders on n images at a time and compute their intermediate
                               results again in the backward pass instead of keeping them. The result is the same, as
                               the encoders treat every image on its own; the memory per step falls by more than half
    --keep_last_encoder        with --encoder_parts and one encoder per camera: the last camera's encoder keeps its
                               intermediate results. They are used first in the backward pass and freed before the other
                               encoder needs memory, so this costs nothing when n is the batch size, and it is faster
    --micro_batch=<n>          process every batch in parts of n samples and add up their gradients before the one optimizer
                               step: the batch size, the number of steps and the loss stay the same, the memory falls.
                               The random crop is drawn once per part instead of once per batch.
    --gpu_mb=<MiB>             never reserve more GPU memory than this, for a GPU shared with other users: the job stops
                               with an out-of-memory error instead of taking theirs
Example:
    uv run --no-sync python scripts/cp/train_ema.py --dataset.repo_id=... --policy.type=diffusion ...
Resuming (--resume=true) restores the raw weights and continues the average from the checkpoint's model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

POWER, MAX_DECAY, IN_MEMORY, AUX, COMPILE, JITTER, NORM_ENV = 0.75, 0.9999, False, 0.0, False, 0.0, 0.0
ENC_PARTS, KEEP_LAST, GPU_MB, MICRO, NO_EMA = 0, False, 0, 0, False
_args = []
for a in sys.argv[1:]:
    if a.startswith("--ema_power="):
        POWER = float(a.split("=", 1)[1])
    elif a.startswith("--ema_max="):
        MAX_DECAY = float(a.split("=", 1)[1])
    elif a == "--in_memory":
        IN_MEMORY = True
    elif a == "--compile":
        COMPILE = True
    elif a == "--no_ema":
        NO_EMA = True
    elif a.startswith("--jitter="):
        JITTER = float(a.split("=", 1)[1])
    elif a == "--norm_env" or a.startswith("--norm_env="):
        NORM_ENV = float(a.split("=", 1)[1]) if "=" in a else 0.05
    elif a.startswith("--encoder_parts="):
        ENC_PARTS = int(a.split("=", 1)[1])
    elif a == "--keep_last_encoder":
        KEEP_LAST = True
    elif a.startswith("--micro_batch="):
        MICRO = int(a.split("=", 1)[1])
    elif a.startswith("--gpu_mb="):
        GPU_MB = int(a.split("=", 1)[1])
    elif a.startswith("--aux_position="):
        AUX = float(a.split("=", 1)[1])
    else:
        _args.append(a)
sys.argv = [sys.argv[0], *_args]

import lerobot.scripts.lerobot_train as lt  # noqa: E402


class EMA:
    def __init__(self, model: torch.nn.Module) -> None:
        self.step = 0
        self.shadow = {k: p.detach().clone() for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        decay = min(MAX_DECAY, 1.0 - (1.0 + self.step) ** -POWER)
        names, params = zip(*model.named_parameters())
        shadow = [self.shadow[k] for k in names]
        torch._foreach_mul_(shadow, decay)
        torch._foreach_add_(shadow, [p.detach() for p in params], alpha=1.0 - decay)

    @torch.no_grad()
    def swap(self, model: torch.nn.Module) -> None:
        for k, p in model.named_parameters():
            tmp = p.detach().clone()
            p.copy_(self.shadow[k])
            self.shadow[k].copy_(tmp)


_ema: EMA | None = None
_aux = None  # AuxPosition, with --aux_position
_env_names: list[str] | None = None  # the entries of observation.environment_state
_update, _save = lt.update_policy, lt.save_checkpoint


def update_policy(train_metrics, policy, *args, **kwargs):
    global _ema
    out = _update(train_metrics, policy, *args, **kwargs)
    if NO_EMA:
        return out
    model = policy.module if hasattr(policy, "module") else policy
    if _ema is None:
        _ema = EMA(model)
    _ema.update(model)
    if _aux is not None:
        _aux.step()
        if _ema.step % 200 == 0:
            print(f"[aux] step {_ema.step}: {_aux.describe()}", flush=True)
    if GPU_MB and (_ema.step == 50 or _ema.step % 1000 == 0):
        used, held = torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20
        print(f"[memory] step {_ema.step}: at most {used} MiB used, {held} MiB reserved, limit {GPU_MB} MiB", flush=True)
    return out


def save_checkpoint(checkpoint_dir, step, cfg, policy, *args, **kwargs):
    from safetensors.torch import save_file

    model = policy.module if hasattr(policy, "module") else policy
    if _ema is not None:
        _ema.swap(model)  # the model now holds the average
    try:
        result = _save(checkpoint_dir=checkpoint_dir, step=step, cfg=cfg, policy=policy, *args, **kwargs)
    finally:
        if _ema is not None:
            _ema.swap(model)
    if _ema is not None:
        raw = {k: p.detach().cpu().contiguous().clone() for k, p in model.named_parameters()}
        state = Path(checkpoint_dir) / "training_state"
        state.mkdir(parents=True, exist_ok=True)
        save_file(raw, str(state / "raw_model.safetensors"))
        if _aux is not None:
            save_file({k: v.detach().cpu().contiguous() for k, v in _aux.head.state_dict().items()}, str(state / "aux_head.safetensors"))
            torch.save(_aux.optimizer.state_dict(), state / "aux_optimizer.pt")
    return result


def _restore_raw(policy_path: Path, model: torch.nn.Module) -> None:
    """The checkpoint's model is the average: keep it as the average and put the raw weights into the model."""
    global _ema
    from safetensors.torch import load_file

    raw = policy_path.parent / "training_state" / "raw_model.safetensors"
    if raw.exists():
        state = load_file(str(raw))
        _ema = EMA(model)
        _ema.step = int(policy_path.resolve().parent.name)  # checkpoints/<step>/pretrained_model
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(state[k].to(p.device))
        print(f"[ema] resumed from the raw weights in {raw}", flush=True)


def _restore_aux(policy_path: Path, aux) -> None:
    """The auxiliary heads and their optimizer as they were at the checkpoint: new random heads would disturb the encoders."""
    from safetensors.torch import load_file

    state = policy_path.parent / "training_state"
    if (state / "aux_head.safetensors").exists():
        aux.head.load_state_dict(load_file(str(state / "aux_head.safetensors")))
        found = (state / "aux_optimizer.pt").exists()  # not in checkpoints written before 25 December
        if found:
            aux.optimizer.load_state_dict(torch.load(state / "aux_optimizer.pt", map_location="cpu", weights_only=True))
        print(f"[aux] resumed the heads from {state}{'' if found else ' (with a new optimizer)'}", flush=True)


def recompute_in_parts(run, size: int):
    """``run`` on ``size`` images at a time, without keeping what only its backward pass needs (--encoder_parts)."""
    from torch.utils.checkpoint import checkpoint

    def call(x):
        if not torch.is_grad_enabled():
            return run(x)
        return torch.cat([checkpoint(run, part, use_reentrant=False, preserve_rng_state=False) for part in x.split(size)])

    return call


def _compile(policy) -> None:
    """Compile the heavy parts in place; nn.Module.compile keeps the parameter names, so checkpoints do not change."""
    if hasattr(policy, "diffusion"):
        encoders = getattr(policy.diffusion, "rgb_encoder", None)
        encoders = [] if encoders is None else encoders if isinstance(encoders, torch.nn.ModuleList) else [encoders]
        parts = [e.backbone for e in encoders] + [policy.diffusion.unet]
    elif hasattr(getattr(policy, "model", None), "backbone"):  # ACT; its layers, as aux_position.py hooks the backbone
        parts = [m for m in policy.model.backbone.children() if any(True for _ in m.parameters())]
    else:
        parts = []
    kept = [policy.diffusion.unet] if hasattr(policy, "diffusion") else []
    if KEEP_LAST and len(parts) > 2:
        kept.append(parts[-2])
    for m in parts:
        m.compile()
        if ENC_PARTS and all(m is not k for k in kept):
            m._compiled_call_impl = recompute_in_parts(m._compiled_call_impl, ENC_PARTS)
    print(f"[compile] {[type(m).__name__ for m in parts]}", flush=True)


def in_parts(policy, size: int, aux=None) -> None:
    """Make policy.forward run a training batch in parts of ``size`` samples (--micro_batch).

    All parts but the last are propagated back at once, which frees their intermediate results; the returned loss has the
    value of the whole batch and carries the gradient of the last part, so LeRobot's own backward completes the sum."""
    inner = policy.forward

    def forward(batch, *args, **kwargs):
        n = len(batch["action"])
        if not policy.training or not torch.is_grad_enabled() or n <= size:
            return inner(batch, *args, **kwargs)
        whole = (aux.targets, aux.view) if aux is not None else None
        total, infos = 0.0, {}
        for i in range(0, n, size):
            part = {k: v[i : i + size] if isinstance(v, (torch.Tensor, list)) and len(v) == n else v
                    for k, v in batch.items() if not (isinstance(v, torch.Tensor) and v.dim() == 0)}  # fmt: skip
            if whole is not None:
                aux.targets = whole[0][i : i + size]
                aux.view = None if whole[1] is None else tuple(v[i : i + size] for v in whole[1])
            loss, info = inner(part, *args, **kwargs)
            share = min(size, n - i) / n
            for k, v in (info or {}).items():
                infos[k] = infos.get(k, 0.0) + v * share if isinstance(v, (int, float)) else v
            total = total + loss.detach() * share
            if i + size < n:
                with torch.autocast("cuda", enabled=False):
                    (loss * share).backward()
                torch.clear_autocast_cache()  # its casted weights belong to the graph that was just freed
        if whole is not None:
            aux.targets, aux.view = whole
        last = loss * share
        return last + (total - last.detach()), infos

    policy.forward = forward


_make_policy = lt.make_policy


def make_policy(cfg, *args, **kwargs):
    global _aux
    policy = _make_policy(cfg, *args, **kwargs)
    resumed = Path(cfg.pretrained_path) if getattr(cfg, "pretrained_path", None) and "--resume=true" in " ".join(_args) else None
    if resumed:
        _restore_raw(resumed, policy)
    if AUX > 0:
        from aux_position import AuxPosition

        _aux = AuxPosition(policy, kwargs["ds_meta"], AUX)
        print(f"[aux] finds {_aux.names} in {list(_aux.head)} images, weight {AUX}", flush=True)
        if resumed:
            _restore_aux(resumed, _aux)
    if COMPILE:
        _compile(policy)
    if MICRO > 0:
        in_parts(policy, MICRO, _aux)
        print(f"[micro] batches in parts of {MICRO} samples", flush=True)
    return policy


_make_dataset = lt.make_dataset


def make_dataset(cfg):
    global _env_names
    dataset = _make_dataset(cfg)
    _env_names = (dataset.meta.features.get("observation.environment_state") or {}).get("names")
    return dataset


_make_processors = lt.make_pre_post_processors


def make_pre_post_processors(*args, **kwargs):
    if NORM_ENV > 0 and kwargs.get("dataset_stats"):  # absent when resuming: the checkpoint holds the ranges
        from norm_env import normalize_environment_state

        kwargs["dataset_stats"] = normalize_environment_state(kwargs["policy_cfg"], kwargs["dataset_stats"], _env_names, NORM_ENV)
    pre, post = _make_processors(*args, **kwargs)
    if _aux is None:
        return pre, post

    class WithPositions(type(pre)):
        def __call__(self, batch):
            _aux.stash(batch)
            return super().__call__(batch)

    pre.__class__ = WithPositions
    return pre, post


lt.update_policy, lt.save_checkpoint, lt.make_policy = update_policy, save_checkpoint, make_policy
lt.make_pre_post_processors, lt.make_dataset = make_pre_post_processors, make_dataset

if __name__ == "__main__":
    print(f"[ema] power {POWER}, max decay {MAX_DECAY}, batches from {'GPU memory' if IN_MEMORY else 'worker processes'}, jitter {JITTER}, norm_env {NORM_ENV}", flush=True)
    if GPU_MB:
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_MB * 2**20 / torch.cuda.get_device_properties(0).total_memory))
    if IN_MEMORY:
        from memory_loader import patch_dataloader

        patch_dataloader(jitter=JITTER)
    lt.main()
