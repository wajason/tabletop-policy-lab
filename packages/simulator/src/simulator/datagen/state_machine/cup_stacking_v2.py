"""Cup-stacking state machine v2: convergence-gated phases under the rollout's joint gains.

Changes against ``CupStackingStateMachine`` (v1), each motivated by a physics-only probe of v1 on the
public evaluation distribution (256 episodes):

1. Phases end on convergence, not after a fixed number of steps. v1 failed 19.5% of the episodes in
   the grasp (hand still 3.1 cm from its target when the gripper closed, median) and 26.2% in the
   placement (hand 4.2 cm off the pink cup when it released), mostly when the blue cup started far
   from the robot. Here a phase ends when the hand is within a tolerance of its target (after a
   minimum duration), or at a time-out.
2. No joint damping override. v1 sets the damping of every joint to 10 on every step, while rollout
   keeps the asset gains (arm 4, fingers 100). Replaying v1's actions with the rollout gains lost
   8.2 points (McNemar p = 0.009) and v1 itself succeeded in 1.2% under those gains. v2 records
   under the same dynamics as rollout.
3. Release, then wait, then retreat. Under the rollout gains v1 lifted the hand while the fingers
   were still opening and dragged the cup off the pink cup. v2 opens the gripper and holds still.
4. Object-centred placement: while carrying, the hand target is shifted by the cup's offset in the
   hand, so that the cup (not the hand) ends above the pink cup.
5. Success is the evaluation term (|dx|, |dy| <= 2 cm and 8-10 cm above), not v1's +-5 cm in x, y.

Each environment runs its own phase sequence; an environment that is done holds its last target
until every environment of the round is done (only frames after task completion are affected).
"""

from __future__ import annotations

import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_inv, quat_mul

from .cup_stacking import (
    _IK_DLS_LAMBDA,
    _MAX_CARTESIAN_DELTA,
    _MAX_ROT_DELTA,
    _clamp_delta,
    _shortest_quat,
    _BLUE_CUP_NAME,
    _GRASP_Z_OFFSET,
    _GRIPPER_CLOSE,
    _GRIPPER_OPEN,
    _HOVER_Z_OFFSET,
    _LIFT_Z_OFFSET,
    _PINK_CUP_NAME,
    CupStackingStateMachine,
)

# Phase ids
HOVER, APPROACH, CLOSE, LIFT, CARRY, LOWER, RELEASE, RETREAT, DONE = range(9)
# (min steps, max steps, position tolerance in m; None = fixed duration of min steps)
PHASES = {
    HOVER: (120, 360, 0.010),
    APPROACH: (20, 240, 0.004),
    CLOSE: (20, 20, None),
    LIFT: (40, 200, 0.015),
    CARRY: (40, 360, 0.004),
    LOWER: (20, 200, 0.004),
    RELEASE: (30, 30, None),
    RETREAT: (45, 45, None),
}
MAX_ROUND_STEPS = 1100  # 18.3 s, below the 20 s evaluation episode
CARRY_CUP_Z = 0.18  # blue cup root above the pink cup root while carrying
# Release height (stack_cup_z option): the blue cup rests on the pink cup with its root about 9.2 cm
# above the pink root. Lowering it into that contact pushed the soft arm (stiffness 80) 12-25 cm aside
# in traced failures, so v2 stops just above the contact and lets the cup drop.

# Evaluation success term (eval/cup_stacking_eval.py)
EVAL_XY_TOL = 0.02
EVAL_Z_RANGE = (0.08, 0.10)
MISSED_GRASP_Z = 0.03  # regrasp: blue cup less than 3 cm above the pink cup when LIFT ends = missed


class CupStackingStateMachineV2(CupStackingStateMachine):
    # Options (ablations set them per run; scripts/cp/sm_physics_probe.py --sm_opts key=value,...)
    carry_max_delta: float = _MAX_CARTESIAN_DELTA  # hand step limit (m per step) while carrying
    lower_max_delta: float = 0.006  # ... while lowering onto the pink cup (slow, so that it does not overshoot)
    stack_cup_z: float = 0.105  # release height of the blue cup root above the pink cup root
    lower_tol: float = 0.003  # position tolerance that ends the lowering
    nullspace_gain: float = 0.0  # posture term (I - J+ J) k (q_rest - q) added to the IK step
    regrasp: float = 0.0  # retries after a missed grasp (blue cup not lifted when LIFT ends): open, back to HOVER

    def setup(self, env) -> None:
        super().setup(env)
        n = env.num_envs
        self._phase = torch.full((n,), HOVER, dtype=torch.long, device=env.device)
        self._t = torch.zeros(n, dtype=torch.long, device=env.device)
        self._err = torch.zeros(n, device=env.device)
        self._round_steps = 0
        self._hold_target = None

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "_phase"):
            self._phase.fill_(HOVER)
            self._t.zero_()
            self._err.zero_()
        self._round_steps = 0
        self._hold_target = None

    @property
    def is_episode_done(self) -> bool:
        return bool((self._phase == DONE).all().item()) or self._round_steps >= MAX_ROUND_STEPS

    def success_mask(self, env) -> torch.Tensor:
        blue = env.scene[_BLUE_CUP_NAME].data.root_pos_w
        pink = env.scene[_PINK_CUP_NAME].data.root_pos_w
        off = blue - pink
        ok = torch.all(torch.abs(off[:, :2]) <= EVAL_XY_TOL, dim=1)
        return ok & (off[:, 2] >= EVAL_Z_RANGE[0]) & (off[:, 2] <= EVAL_Z_RANGE[1])

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        blue = env.scene[_BLUE_CUP_NAME].data.root_pos_w
        pink = env.scene[_PINK_CUP_NAME].data.root_pos_w
        ee = self._ee_pos_w(robot)
        n, dev = env.num_envs, env.device
        if self._initial_ee_pos_w is None:
            self._initial_ee_pos_w = ee.clone()
        if self._hold_target is None:
            self._hold_target = ee.clone()
            self._lift_target = ee.clone()
            self._cup_in_hand = torch.zeros_like(ee)
            self._hover_from = ee.clone()
            self._retries = torch.zeros(n, dtype=torch.long, device=dev)
        # the blue cup is off the table (both cups rest at the same height)
        self._cup_lifted = (blue[:, 2] - pink[:, 2]) > MISSED_GRASP_Z

        def above(p, dz):
            t = p.clone()
            t[:, 2] += dz
            return t

        # Targets that would move with the object are latched when their phase starts: a target that
        # follows the carried cup never converges (v1 hid this with fixed phase lengths).
        first = self._t == 0
        m = first & (self._phase == LIFT)
        self._lift_target[m] = above(ee, _LIFT_Z_OFFSET)[m]
        m = first & (self._phase == CARRY)
        self._cup_in_hand[m] = (ee - blue)[m]  # offset of the hand from the cup, measured once it is lifted
        m = first & (self._phase == HOVER)
        self._hover_from[m] = ee[m]  # the start, or where the hand is after a missed grasp

        # Hand target per phase, all envs at once; then pick each env's own.
        alpha = torch.clamp(self._t.float() / max(PHASES[HOVER][0] - 1, 1), max=1.0).unsqueeze(1)
        hover = (1 - alpha) * self._hover_from + alpha * above(blue, _HOVER_Z_OFFSET)
        # Carry the cup 18 cm above the pink cup, then lower it to 9.5 cm (middle of the 8-10 cm success band).
        carry = above(pink, CARRY_CUP_Z) + self._cup_in_hand
        lower = above(pink, self.stack_cup_z) + self._cup_in_hand
        targets = {
            HOVER: hover,
            APPROACH: above(blue, _GRASP_Z_OFFSET),
            CLOSE: blue.clone(),  # as v1: the hand keeps descending while the fingers close
            LIFT: self._lift_target,
            CARRY: carry,
            LOWER: lower,
            RELEASE: self._hold_target,
            RETREAT: above(pink, _LIFT_Z_OFFSET),
            DONE: self._hold_target,
        }
        target = torch.zeros_like(ee)
        for ph, tgt in targets.items():
            m = self._phase == ph
            target[m] = tgt[m]
        closed = (self._phase >= CLOSE) & (self._phase <= LOWER)
        gripper = torch.where(closed, _GRIPPER_CLOSE, _GRIPPER_OPEN).to(ee.dtype).unsqueeze(1)
        self._err = torch.linalg.norm(ee - target, dim=1)
        # Remember where the hand is when the release starts, and hold it there (RELEASE) and when done.
        entering_hold = (self._phase == LOWER) | (self._phase == RETREAT)
        self._hold_target[entering_hold] = ee[entering_hold]

        quat = self._gripper_down_quat_w(robot, n, dev, robot.data.root_quat_w.dtype)
        max_delta = torch.full_like(self._err, _MAX_CARTESIAN_DELTA)
        max_delta[self._phase == CARRY] = self.carry_max_delta
        max_delta[self._phase == LOWER] = self.lower_max_delta
        return self._ik_action(env, target, quat, gripper, max_delta)

    def _ik_action(self, env, target_pos_w, target_quat_w, gripper, max_delta) -> torch.Tensor:
        """v1's damped-least-squares IK step with a per-env step limit and an optional null-space posture term."""
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_inv = quat_inv(robot.data.root_quat_w)
        d = quat_apply(root_quat_inv, target_pos_w - root_pos_w) - quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        norm = torch.linalg.norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
        d = d * torch.clamp(max_delta.unsqueeze(1) / norm, max=1.0)
        dq_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        drot = _clamp_delta(quat_apply(root_quat_inv, axis_angle_from_quat(dq_w)), _MAX_ROT_DELTA)
        pose_delta = torch.cat([d, drot], dim=-1).unsqueeze(-1)
        jac = self._ee_jacobian_root(robot)
        jac_t = jac.transpose(1, 2)
        lam = (_IK_DLS_LAMBDA**2) * torch.eye(jac.shape[1], device=jac.device, dtype=jac.dtype)
        jac_pinv = jac_t @ torch.inverse(jac @ jac_t + lam)
        dq = (jac_pinv @ pose_delta).squeeze(-1)
        q = self._arm_joint_pos(robot)
        if self.nullspace_gain > 0:
            null = torch.eye(jac.shape[2], device=jac.device, dtype=jac.dtype) - jac_pinv @ jac
            q_rest = self._rest_joint_pos[:, self._arm_joint_ids]
            dq = dq + (null @ (self.nullspace_gain * (q_rest - q)).unsqueeze(-1)).squeeze(-1)
        q_target = self._clamp_arm_joint_pos(robot, q + dq)
        return torch.cat([q_target, gripper], dim=-1)

    def advance(self) -> None:
        self._round_steps += 1
        self._t += 1
        nxt = torch.zeros_like(self._phase, dtype=torch.bool)
        for ph, (tmin, tmax, tol) in PHASES.items():
            m = self._phase == ph
            if ph == LOWER:
                tol = self.lower_tol
            if tol is None:
                done = self._t >= tmin
            else:
                done = ((self._t >= tmin) & (self._err < tol)) | (self._t >= tmax)
            nxt |= m & done
        new_phase = self._phase + 1
        if self.regrasp > 0 and hasattr(self, "_cup_lifted"):
            missed = nxt & (self._phase == LIFT) & ~self._cup_lifted & (self._retries < int(self.regrasp))
            new_phase = torch.where(missed, torch.full_like(new_phase, HOVER), new_phase)
            self._retries += missed.long()
        self._phase = torch.where(nxt, new_phase, self._phase)
        self._t = torch.where(nxt, torch.zeros_like(self._t), self._t)
        self._episode_done = self.is_episode_done
