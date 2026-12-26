"""Per-episode record of what the hand and the objects did, for stage_report.py: the scene at 10 Hz and at every closing.

State columns: for each tracked object x, y, z and quaternion (w, x, y, z); hand x, y, z; finger opening; then x, y, z of
the rigid objects that the task does not move (the plate). Positions in the env frame.
"""

from __future__ import annotations

import numpy as np
import torch

HZ = 60


class StageTrace:
    def __init__(self, env, objects: list[str], hand_index: int, hz: int = 10) -> None:
        self.env, self.objects, self.hand, self.every = env, objects, hand_index, HZ // hz
        self.others = [o for o in env.scene.rigid_objects if o not in objects]
        self.rows: dict[str, list] = {"traj": [], "closings": []}

    def columns(self) -> list[str]:
        cols = [f"{o}.{k}" for o in self.objects for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
        return [*cols, "hand.x", "hand.y", "hand.z", "fingers", *(f"{o}.{k}" for o in self.others for k in "xyz")]

    def state(self) -> np.ndarray:
        scene, robot = self.env.scene, self.env.scene["robot"]
        o = scene.env_origins
        parts = [p for n in self.objects for p in (scene[n].data.root_pos_w - o, scene[n].data.root_quat_w)]
        parts += [robot.data.body_pos_w[:, self.hand] - o, robot.data.joint_pos[:, -2:].sum(dim=1, keepdim=True)]
        parts += [scene[n].data.root_pos_w - o for n in self.others]
        return torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)

    def start_round(self) -> None:
        self.step, self.closed = 0, np.zeros(self.env.num_envs, dtype=bool)
        self.traj, self.closings = [], [[] for _ in range(self.env.num_envs)]

    def before_step(self, action: torch.Tensor, done: torch.Tensor) -> None:
        live = ~done.cpu().numpy()
        closing = (action[:, 7] < 0).cpu().numpy()
        new = live & closing & ~self.closed
        if self.step % self.every == 0 or new.any():
            s = self.state()
            if self.step % self.every == 0:
                self.traj.append(np.where(live[:, None], s, np.nan))
            for i in np.flatnonzero(new):
                self.closings[i].append(np.concatenate([[self.step], s[i]]))
        self.closed[live] = closing[live]
        self.step += 1

    def end_round(self, batch: int) -> None:
        traj = np.stack(self.traj, axis=1)
        self.rows["traj"] += [t[~np.isnan(t[:, 0])] for t in traj[:batch]]
        self.rows["closings"] += [np.array(c, np.float32).reshape(len(c), traj.shape[2] + 1) for c in self.closings[:batch]]

    def arrays(self) -> dict[str, np.ndarray]:
        """Arrays for np.savez; episodes have different lengths, so they are concatenated and cut by *_len."""
        out = {"stage_columns": np.array(self.columns())}
        for k, rows in self.rows.items():
            out[f"stage_{k}"], out[f"stage_{k}_len"] = np.concatenate(rows).astype(np.float32), np.array([len(r) for r in rows])
        return out
