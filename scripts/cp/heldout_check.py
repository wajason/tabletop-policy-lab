"""Did an image policy learn the task or its recordings? Open-loop errors on episodes with and without training.

A closed-loop rollout needs the simulator's cameras. This check needs only recorded frames, also on a CPU: the policy sees the
camera images and joint positions of recorded frames and its next actions are compared with the demonstrator's. If the
errors on episodes with object positions that were not in the training set are much larger than on training episodes,
the policy has memorised its data and needs more or more varied episodes. It is not a success rate, and it selects nothing.

    python scripts/cp/heldout_check.py <checkpoint folder .../060000> --train datasets/local/A --test datasets/local/B

Test episodes that start with the objects within --apart cm of a training episode are left out. Errors: distance in cm
between the fingertip positions of the two joint commands (forward kinematics), mean over the executed steps; share of
steps with the same gripper command and, with --aux_position checkpoints, the object
positions read from the images by the auxiliary heads (front: position in the scene; wrist: objects in view).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from aux_position import FRONT, STATE, VIEW_STD, WRIST, AuxPosition
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from safetensors.torch import load_file
from wrist_view import FOCAL, hand_pose

TIP = 0.1034  # m, from panda_hand to the point between the fingertips


def frames_of(root: str) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))]
    return pd.concat(parts).sort_values("index").reset_index(drop=True)


def starts(table: pd.DataFrame, keys: list[str]) -> np.ndarray:
    first = table.groupby("episode_index").first()
    return np.concatenate([np.stack(first[k])[:, :3] for k in keys], axis=1)


def tips(joints: np.ndarray) -> np.ndarray:
    pose = hand_pose(torch.as_tensor(joints.reshape(-1, joints.shape[-1]), dtype=torch.float64))
    return (pose[:, :3, 3] + TIP * pose[:, :3, 2]).numpy().reshape(*joints.shape[:-1], 3)


def summary(x: np.ndarray) -> dict:
    return {"n": len(x), "median": np.median(x), "p90": np.percentile(x, 90)} if len(x) else {"n": 0}


def pick(table: pd.DataFrame, episodes: np.ndarray, per_episode: int, steps: int) -> list[int]:
    out = []
    for e in episodes:
        idx = table.index[table.episode_index == e].to_numpy()
        out += [int(i) for i in idx[np.linspace(0, len(idx) - steps - 1, per_episode).round().astype(int)]]
    return out


def evaluate(policy, pre, post, aux, root: str, table: pd.DataFrame, rows: list[int], steps: int, batch: int) -> dict:
    data = LeRobotDataset(f"local/{Path(root).name}", root=root, video_backend="torchcodec")
    action = np.stack(table["action"])
    pos, grip, front, wrist, seen_all = [], [], [], [], []
    for s in range(0, len(rows), batch):
        part = rows[s : s + batch]
        items = [data[i] for i in part]
        assert [int(it["index"]) for it in items] == part
        obs = {k: torch.stack([it[k] for it in items]) for k in (STATE, *policy.config.image_features)}
        obs["task"] = [it["task"] for it in items]
        if aux is not None:
            aux.stash({**obs, **{k: torch.stack([it[k] for it in items]) for k in aux.keys}})
            aux.outputs.clear()
        policy.reset()
        ready = pre(obs)
        with torch.no_grad():
            got = np.stack([post(policy.select_action(ready)).cpu().numpy() for _ in range(steps)], axis=1)
        want = np.stack([action[i : i + steps] for i in part])
        pos.append(np.linalg.norm(tips(got) - tips(want), axis=-1).mean(axis=1) * 100)
        grip.append(((got[..., -1] > 0) == (want[..., -1] > 0)).mean(axis=1))
        if aux is not None:
            with torch.no_grad():
                p = aux.head["front"](aux.features(FRONT).float())
                off = ((p - (aux.targets - aux.mean) / aux.std) * aux.std * 100).view(len(part), len(aux.keys), -1)
                front.append(torch.linalg.norm(off[..., :2], dim=-1).numpy())
                if aux.base is not None:
                    uv, depth, seen = aux.view
                    q = aux.head["wrist"](aux.features(WRIST).float()).view(uv.shape) * VIEW_STD - uv
                    wrist.append((torch.linalg.norm(q * uv.new_tensor([1.0, 0.75]), dim=-1) * depth / FOCAL * 100).numpy())
                    seen_all.append(seen.numpy())
        print(f"  {s + len(part)}/{len(rows)}", end="\r", flush=True)
    pos, grip = np.concatenate(pos), np.concatenate(grip)
    out = {"frames": len(rows), "fingertip_cm": summary(pos), "gripper_agreement": grip.mean()}
    if aux is not None:
        front = np.concatenate(front)
        out["front_cm"] = {n: summary(front[:, i]) for i, n in enumerate(aux.names)}
        if wrist:
            wrist, seen = np.concatenate(wrist), np.concatenate(seen_all).astype(bool)
            out["wrist_cm"] = {n: summary(wrist[seen[:, i], i]) for i, n in enumerate(aux.names)}
    return json.loads(json.dumps(out, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--apart", type=float, default=0.5, help="cm")
    ap.add_argument("--frames", type=int, default=12, help="per episode")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    torch.manual_seed(0)
    folder = a.checkpoint / "pretrained_model"
    kind = json.loads((folder / "config.json").read_text())["type"]
    policy = get_policy_class(kind).from_pretrained(folder, local_files_only=True).to(a.device).eval()
    over = {"device_processor": {"device": a.device}}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(folder), preprocessor_overrides=over)
    head = a.checkpoint / "training_state/aux_head.safetensors"
    aux = None
    if head.exists():
        aux = AuxPosition(policy, LeRobotDataset(f"local/{Path(a.train).name}", root=a.train).meta, 0.0)
        aux.head.load_state_dict(load_file(head))
        aux.head.eval()
    steps = policy.config.n_action_steps
    train, test = frames_of(a.train), frames_of(a.test)
    keys = sorted(k for k in train.columns if k.startswith("object_position."))
    dist = np.linalg.norm(starts(test, keys)[:, None] - starts(train, keys)[None], axis=-1).min(axis=1) * 100
    new = np.flatnonzero(dist > a.apart)
    old = np.sort(np.random.default_rng(0).choice(train.episode_index.nunique(), len(new), replace=False))
    print(f"{kind}, {steps} steps; {len(new)} of {len(dist)} test episodes are at least {a.apart} cm from every training start")
    out = {"checkpoint": str(a.checkpoint), "steps": steps, "episodes": len(new)}
    for name, root, table, eps in (("not trained", a.test, test, new), ("trained", a.train, train, old)):
        out[name] = evaluate(policy, pre, post, aux, root, table, pick(table, eps, a.frames, steps), steps, a.batch)
        print(name, json.dumps(out[name]))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
