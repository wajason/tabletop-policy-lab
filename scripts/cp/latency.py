"""Time of one inference of an image policy: from two camera images and the joint positions to eight joint commands.

One environment, as on a real robot. The images start in main memory as 480 x 640 x 3 bytes and the commands end there, so
copying, scaling, the vision encoders, the denoising steps and the conversion back are all included. The policy executes 8 steps at 60 Hz per inference; it keeps
up with the robot when an inference takes less than 8 / 60 s = 133 ms.

    python scripts/cp/latency.py <checkpoint folder .../060000> [--device cuda] [--repeat 300] [--json out.json]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeat", type=int, default=300)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    folder = a.checkpoint / "pretrained_model"
    policy = get_policy_class("diffusion").from_pretrained(folder, local_files_only=True).to(a.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(folder), preprocessor_overrides={"device_processor": {"device": a.device}})
    steps = policy.config.n_action_steps
    rng = np.random.default_rng(0)
    pictures = {k: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for k in policy.config.image_features}
    env = policy.config.input_features.get("observation.environment_state")
    ms = []
    for i in range(a.repeat + 20):
        t = time.perf_counter()
        obs = {k: torch.from_numpy(v).to(a.device).permute(2, 0, 1)[None].float() / 255 for k, v in pictures.items()}
        obs["observation.state"] = torch.zeros(1, 9)
        if env:
            obs["observation.environment_state"] = torch.zeros(1, env.shape[0])
        policy.reset()
        ready = pre({**obs, "task": [""]})
        with torch.inference_mode():
            out = [post(policy.select_action(ready)).cpu().numpy() for _ in range(steps)]
        assert len(out) == steps
        if i >= 20:                                              # the first ones include one-time setup
            ms.append(1000 * (time.perf_counter() - t))
    q = {f"p{p}": float(np.percentile(ms, p)) for p in (50, 95, 99)}
    name = torch.cuda.get_device_name() if a.device == "cuda" else f"CPU, {torch.get_num_threads()} threads"
    result = {"checkpoint": str(a.checkpoint), "device": name, "repeat": a.repeat, "steps_per_inference": steps, "budget_ms": 1000 * steps / 60,
              "denoising_steps": policy.config.num_inference_steps, "parameters": sum(p.numel() for p in policy.parameters()), "ms": q, "fastest_ms": float(min(ms)), "largest_ms": float(max(ms))}
    print(json.dumps(result, indent=1))
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
