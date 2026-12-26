"""Does an instructed pick policy follow the text? Offline check that changes only the instruction, also on a CPU.

The policy gets recorded frames from the approach three times, each time with another target named in the text. Images, joint
positions and the random numbers of the sampler stay the same, so every difference between the commands comes from the text.
For each of the two texts that do not belong to the recording we ask: did the commanded fingertip position move, seen from
above, from the recorded target towards the named block? Chance is one half. This is not a success rate.

    python scripts/cp/instruction_check.py <checkpoint folder .../060000> --data datasets/local/colorpick_img_r1lang
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from heldout_check import frames_of, tips
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from stats import wilson
from wrist_view import ROBOT_BASE

ENV, STATE = "observation.environment_state", "observation.state"


def towards(shift: np.ndarray, way: np.ndarray) -> np.ndarray:
    """Cosine between the horizontal parts of two (n, 3) arrays."""
    u, v = shift[:, :2], way[:, :2]
    return (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seconds", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    torch.manual_seed(0)
    folder = a.checkpoint / "pretrained_model"
    policy = get_policy_class("diffusion").from_pretrained(folder, local_files_only=True).to("cpu").eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(folder), preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    z = np.load(folder / "text_embedding.npz")
    texts, vectors = [str(t) for t in z["texts"]], z["vectors"]
    data = LeRobotDataset(f"local/{Path(a.data).name}", root=a.data, video_backend="torchcodec")
    table = frames_of(a.data)
    names = sorted(k.removeprefix("object_position.") for k in table.columns if k.startswith("object_position."))
    words = {"blue_block": ("blue", "cylinder"), "red_block": ("red", "triangle"), "green_block": ("green", "bridge")}
    say = {n: [i for i, t in enumerate(texts) if any(w in t for w in words[n])] for n in names}
    assert all(len(v) == 2 for v in say.values()), say
    chosen = np.sort(np.random.default_rng(0).choice(table.episode_index.nunique(), a.episodes, replace=False))
    first = table.groupby("episode_index")["index"].min().to_numpy()
    rows = [int(first[e] + round(s * 60)) for e in chosen for s in a.seconds]
    part = table.iloc[rows]
    base = np.array(ROBOT_BASE[names[0]])
    p = np.stack([np.stack(part[f"object_position.{n}"]) for n in names], axis=1) - base
    blocks = np.stack([p[..., 1], -p[..., 0], p[..., 2]], axis=-1)
    told = np.array([next(k for k, n in enumerate(names) if any(w in data.meta.tasks.index[t] for w in words[n])) for t in part.task_index])
    images = [data[r] for r in rows]
    goals = np.zeros((len(names), len(rows), 3))
    for k, n in enumerate(names):
        for s in range(0, len(rows), a.batch):
            it = images[s : s + a.batch]
            obs = {key: torch.stack([x[key] for x in it]) for key in (STATE, *policy.config.image_features)}
            obs[ENV] = torch.from_numpy(np.stack([vectors[say[n][(s + j) % 2]] for j in range(len(it))]))
            policy.reset()
            torch.manual_seed(s)  # the same noise for every text
            ready = pre({**obs, "task": [""] * len(it)})
            with torch.no_grad():
                got = [post(policy.select_action(ready)).numpy() for _ in range(policy.config.n_action_steps)]
            goals[k, s : s + a.batch] = tips(got[-1])
    n, frame = len(rows), np.arange(len(rows))
    shift, way, second = [], [], []
    for d in (1, 2):
        other = (told + d) % len(names)
        shift.append(goals[other, frame] - goals[told, frame])
        way.append(blocks[frame, other] - blocks[frame, told])
        second.append(np.tile(a.seconds, len(chosen)))
    cos, size, second = (
        towards(np.concatenate(shift), np.concatenate(way)),
        np.linalg.norm(np.concatenate(shift)[:, :2], axis=1) * 100,
        np.concatenate(second),
    )
    result = {"frames": n, "episodes": len(chosen)}
    for key, m in [("all", np.ones(2 * n, bool)), *((f"{t} s", second == t) for t in a.seconds)]:
        k, total = int((cos[m] > 0).sum()), int(m.sum())
        lo, hi = wilson(k, total)
        result[key] = {"towards_named": [k, total], "median_shift_cm": float(np.median(size[m])), "median_cos": float(np.median(cos[m]))}
        print(
            f"{key}: {k}/{total} shifts towards the named block ({100 * lo:.1f}-{100 * hi:.1f}%), median shift {np.median(size[m]):.2f} cm, median cosine {np.median(cos[m]):.3f}"
        )
    # frames of one episode are not independent: per episode the share of its shifts towards the named block, resampled over episodes
    per = (cos > 0).reshape(2, len(chosen), len(a.seconds)).mean(axis=(0, 2))
    boot = np.random.default_rng(0).choice(per, (10000, len(per))).mean(axis=1)
    result["by_episode"] = {"all_shifts_right": int((per == 1).sum()), "interval": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    print(f"by episode: every shift right in {result['by_episode']['all_shifts_right']}/{len(per)} episodes, 95% interval of the share", result["by_episode"]["interval"])
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
