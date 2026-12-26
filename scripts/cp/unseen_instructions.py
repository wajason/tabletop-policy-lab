"""Which block does an instructed policy go for when the sentence was never in its training data? Offline, only the text changes.

The policy gets recorded frames (0.5, 1.0 and 1.5 s after the start) of episodes that it was not trained on. For every frame
the commanded fingertip position after the executed steps is computed for each sentence, with the same images, joints and
random numbers. The two sentences per block of the training data give the reference positions of the three blocks; the block whose reference (mean of
its two sentences) is nearest to the command under the new sentence counts as the choice of the policy. Chance is one in
three. "known" repeats this for the training sentences, each compared with references that leave it out. It is not a success rate.

The sentences were written down before the first run:
  known     the six sentences of the training data
  sentence  new sentence, words of the training data (color and name together)
  synonym   new words for the color or the shape
  mention   the sentence names two blocks; the first or the second is the one to pick

    python scripts/cp/unseen_instructions.py <checkpoint folder .../060000> --data datasets/local/colorpick_img_r1 [--device cuda]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from heldout_check import frames_of, tips
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from text_embed import TextEncoder

ENV, STATE = "observation.environment_state", "observation.state"
BLOCKS = ("green", "blue", "red")
KNOWN = {"green": ("green object", "bridge"), "blue": ("blue object", "cylinder"), "red": ("red object", "triangle")}
NOUN = {"green": "bridge", "blue": "cylinder", "red": "triangle"}
SENTENCES = {
    "sentence": {b: (f"move the {b} {NOUN[b]} into the box", f"put the {b} {NOUN[b]} inside the container", f"please collect the {b} {NOUN[b]}") for b in BLOCKS},
    "synonym": {"green": ("grab the emerald block", "pick up the arch"), "blue": ("grab the navy block", "pick up the tube"), "red": ("grab the crimson block", "pick up the wedge")},
    "mention": {"green": ("pick up the green object, not the blue one", "leave the red object and pick up the green object"),
                "blue": ("pick up the blue object, not the red one", "leave the green object and pick up the blue object"),
                "red": ("pick up the red object, not the green one", "leave the blue object and pick up the red object")},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seconds", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    folder = a.checkpoint / "pretrained_model"
    policy = get_policy_class("diffusion").from_pretrained(folder, local_files_only=True).to(a.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(folder), preprocessor_overrides={"device_processor": {"device": a.device}})
    z = np.load(folder / "text_embedding.npz")
    trained = {str(t): v for t, v in zip(z["texts"], z["vectors"])}
    texts = [(g, b, t) for g, d in SENTENCES.items() for b, ts in d.items() for t in ts]
    texts = [("known", b, next(t for t in trained if f"the {w} and" in t)) for b in BLOCKS for w in KNOWN[b]] + texts
    encoder = TextEncoder()
    vector = {t: trained.get(t, encoder.encode([t])[0]) for _, _, t in texts}
    assert np.allclose(encoder.encode(list(trained)), np.stack(list(trained.values())), atol=1e-4), "the encoder is not the one of the training"
    data = LeRobotDataset(f"local/{Path(a.data).name}", root=a.data, video_backend="torchcodec")
    table = frames_of(a.data)
    chosen = np.sort(np.random.default_rng(0).choice(table.episode_index.nunique(), a.episodes, replace=False))
    first = table.groupby("episode_index")["index"].min().to_numpy()
    rows = [int(first[e] + round(s * 60)) for e in chosen for s in a.seconds]
    items = [data[r] for r in rows]
    goal = {}
    for _, _, t in texts:
        out = []
        for s in range(0, len(rows), a.batch):
            it = items[s : s + a.batch]
            obs = {k: torch.stack([x[k] for x in it]).to(a.device) for k in (STATE, *policy.config.image_features)}
            obs[ENV] = torch.from_numpy(np.repeat(vector[t][None], len(it), 0)).float().to(a.device)
            policy.reset()
            torch.manual_seed(s)  # the same noise for every sentence
            ready = pre({**obs, "task": [""] * len(it)})
            with torch.no_grad():
                got = [post(policy.select_action(ready)).cpu().numpy() for _ in range(policy.config.n_action_steps)]
            out.append(tips(got[-1]))
        goal[t] = np.concatenate(out)
    episode = np.repeat(np.arange(len(chosen)), len(a.seconds))
    result = {"checkpoint": str(a.checkpoint), "data": a.data, "frames": len(rows), "episodes": len(chosen), "groups": {}, "sentences": []}
    for g, b, t in texts:
        ref = {c: np.mean([goal[u] for h, d, u in texts if h == "known" and d == c and u != t], axis=0) for c in BLOCKS}
        far = np.stack([np.linalg.norm(goal[t] - ref[c], axis=1) for c in BLOCKS], axis=1)
        pick = far.argmin(axis=1)
        right = pick == BLOCKS.index(b)
        result["sentences"].append({"group": g, "block": b, "text": t, "right": int(right.sum()), "n": len(right), "last": int(right[np.arange(len(right)) % len(a.seconds) == len(a.seconds) - 1].sum()),
                                    "chosen": {c: int((pick == i).sum()) for i, c in enumerate(BLOCKS)}, "per_episode": np.bincount(episode, right).astype(int).tolist()})
    rng = np.random.default_rng(1)
    for g in ("known", *SENTENCES):
        s = [x for x in result["sentences"] if x["group"] == g]
        k, n = sum(x["right"] for x in s), sum(x["n"] for x in s)
        per = np.array([x["per_episode"] for x in s]).sum(0) / (len(s) * len(a.seconds))   # share of right choices per episode
        boot = np.percentile([rng.choice(per, len(per)).mean() for _ in range(10000)], [2.5, 97.5])   # episodes are drawn, not frames
        result["groups"][g] = {"right": k, "n": n, "share": k / n, "interval_by_episode": boot.tolist(), "last": [sum(x["last"] for x in s), len(s) * len(chosen)]}
        print(f"{g:9s} {k}/{n} = {100 * k / n:.1f}%  [{100 * boot[0]:.1f}, {100 * boot[1]:.1f}] (episodes resampled); {a.seconds[-1]} s after the start {result['groups'][g]['last']}")
    for x in result["sentences"]:
        print(f"  {x['group']:9s} {x['block']:6s} {x['right']:3d}/{x['n']}  {x['chosen']}  {x['text']}")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
