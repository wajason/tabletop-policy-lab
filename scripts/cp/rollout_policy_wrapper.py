"""Less copying, and an optional instruction embedding, around the policy class of scripts/rollout.py.

wrap(rollout_module) replaces LeRobotSyncPolicy.get_action and __init__ of the loaded module. The actions are those of
the official code; tests/test_rollout_policy_wrapper.py compares them. For ACT and diffusion the images of all
environments are prepared in one batch on the policy's device; the official code prepares them one by one on the CPU,
which took most of the time of an evaluation with 48 environments. BATCHED = False switches this off.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ENV_STATE = "observation.environment_state"
BATCHED = True
TABLE = "text_embedding.npz"  # written by add_text_embedding.py, copied into the checkpoint by experiments/image/train.sh


class _OnCpu:
    """A batch of camera images, copied to the CPU once; answers the calls of _build_raw_observation."""

    def __init__(self, images: torch.Tensor) -> None:
        self.array = images.cpu().numpy().astype(np.uint8)

    def cpu(self):
        return self

    def numpy(self):
        return self

    def astype(self, dtype):
        assert dtype == np.uint8
        return self.array


def action_queue(policy):
    """The policy's queue of predicted actions still to be executed, or None if it has no such queue."""
    queues = getattr(policy, "_queues", None)
    if isinstance(queues, dict) and "action" in queues:
        return queues["action"]
    return getattr(policy, "_action_queue", None)


def _batch(policy, observation: dict, vectors: dict | None) -> dict | None:
    """The prepared observation of all environments at once, or None if this policy needs the official way."""
    config = policy.policy.config
    if not BATCHED or config.type not in ("act", "diffusion"):  # SmolVLA tokenizes the task text of every environment
        return None
    images = {}
    for key in policy.camera_keys:
        x = observation[key]
        if tuple(config.image_features[f"observation.images.{key}"].shape[1:]) != tuple(x.shape[1:3]):
            return None  # the official code would resize
        # divide by a tensor: with a Python number, CUDA multiplies by 1/255, which differs in the last bit
        x = x.to(policy.device).to(torch.uint8).permute(0, 3, 1, 2).to(torch.float32)
        images[f"observation.images.{key}"] = (x / torch.full((), 255.0, device=x.device)).contiguous()
    joints = observation["joint_pos"][:, : len(policy.state_joint_names)].to(torch.float32)
    task = observation["task_description"]
    texts = task if isinstance(task, list) else [task] * len(joints)
    batch = {"observation.state": joints, **images, "task": texts}
    if vectors is not None:
        batch[ENV_STATE] = torch.cat([vectors[t] for t in texts])
    return policy.preprocessor(batch)


def wrap(rollout) -> None:
    cls = rollout.LeRobotSyncPolicy
    official_init, official_action = cls.__init__, cls.get_action
    official_observation = rollout.raw_observation_to_observation

    def __init__(self, policy_type, pretrained_name_or_path, *args, **kwargs):
        official_init(self, policy_type, pretrained_name_or_path, *args, **kwargs)
        self.text_vectors = None
        table = Path(pretrained_name_or_path) / TABLE
        if table.exists():
            z = np.load(table, allow_pickle=False)
            vectors = {str(t): torch.from_numpy(v).float().unsqueeze(0) for t, v in zip(z["texts"], z["vectors"])}

            self.text_vectors = vectors

            def with_text(raw, features, image_features):
                observation = official_observation(raw, features, image_features)
                observation[ENV_STATE] = vectors[raw["task"]]
                return observation

            rollout.raw_observation_to_observation = with_text
            print(f"[wrapper] instruction embeddings of {len(vectors)} texts", flush=True)

    def get_action(self, observation_dict):
        queue = action_queue(self.policy)
        # The queue holds the actions of the next len(queue) steps; the inference after them reads the last
        # n_obs_steps observations.
        if queue is not None and len(queue) >= getattr(self.policy.config, "n_obs_steps", 1):
            with torch.inference_mode():
                action = self.postprocessor(queue.popleft())
            return torch.from_numpy(self._convert_actions_to_leisaac(action))
        batch = _batch(self, observation_dict, self.text_vectors)
        if batch is not None:
            return torch.from_numpy(self._convert_actions_to_leisaac(self._predict_lerobot_actions(batch)))
        observation = dict(observation_dict)
        for key in self.camera_keys:
            observation[key] = _OnCpu(observation[key])
        return official_action(self, observation)

    cls.__init__, cls.get_action = __init__, get_action
