"""State machine v2 for the multi-object tasks (cutlery arrangement, toy blocks collection).

Same changes as cup_stacking_v2.py, motivated by the physics-only probes of the original v1 state
machines on the public evaluation distribution:

1. Phases end on convergence (hand within a tolerance of its target after a minimum duration) or at a
   time-out, instead of after a fixed number of steps. In the cutlery probe, the hand was 5.5 cm
   from the fork when v1 closed the gripper in the episodes where the fork was never lifted (median;
   1.4 cm when it was lifted).
2. No joint damping override: the demonstrations are recorded with the gains that rollout uses.
3. Targets that would follow the carried object are latched when their phase starts; while carrying
   and lowering, the hand target is shifted by the object's offset in the hand (object-centred
   placement); the lowering is slow and stops above the surface; release, wait, then retreat.
4. Success is the evaluation term of the task.

The grasp geometry of v1 (hover and grasp heights, retreat toward the robot, per-object offsets and
yaw rules, drop points) is kept, so that v1 and v2 differ only in the control logic.
Each environment runs its own (object, phase) sequence.
"""

from __future__ import annotations

import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_inv, quat_mul

from . import cutlery_arrangement as cut
from . import toy_blocks_collection as toy

HOVER, APPROACH, CLOSE, LIFT, CARRY, LOWER, RELEASE, RETREAT = range(8)
DONE = 99


def alpha_now(t: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """(n, 1): how much of a ramp of ``steps`` steps is done at step ``t``."""
    return torch.clamp(t.float() / (steps - 1).clamp_min(1), max=1.0).unsqueeze(1)


class _GatedPickPlace:
    """Per-env (object, phase) machine; subclasses define the objects, the targets and the success term."""

    m = None  # the v1 module (constants and helpers)
    OBJECTS: tuple[str, ...] = ()
    # (min steps, max steps, tolerance m; None = fixed duration)
    PHASES: dict[int, tuple[int, int, float | None]] = {}
    MAX_ROUND_STEPS = 10_000
    lower_max_delta: float = 0.006
    nullspace_gain: float = 0.0
    # Guarded moves: v1's approach and release targets lie below what the hand can reach (the fingers
    # touch the table or the box first), and v1 ends those phases after a fixed time. Here they also end
    # when the hand has stopped (moved less than stall_eps per step for stall_steps steps).
    stall_eps: float = 0.0005
    stall_steps: float = 15
    # Placement accuracy (v3 options, off in v2). While lowering, the hand drifts sideways (5 cm in the
    # cutlery probe: the joint-space PD lags the IK steps along an arc), and v2 releases as soon as the hand
    # stops, i.e. when the carried object touches the table, before the drift is corrected.
    # lower_xy_delta > 0: in LOWER, the horizontal and the vertical step are limited separately (the
    # horizontal correction no longer shares the per-step budget with the descent);
    # stall_xy_tol > 0: a stall ends LOWER only when the hand is within this horizontal distance of its target.
    lower_xy_delta: float = 0.0
    stall_xy_tol: float = 0.0
    # Lift for far objects (v3 options). Lifting 20 cm straight up at the edge of the workspace stretches the
    # arm to full extension, and the following carry became unstable (hand thrown 40 cm off, knife dropped,
    # in the cutlery probe when the knife started beyond y 3.20). lift_z > 0 replaces v1's lift height;
    # lift_pull moves the hand this far toward the robot base during the lift.
    lift_z: float = 0.0
    lift_pull: float = 0.0
    carry_z: float = 0.0  # > 0 (m): height of the hand above the place point in CARRY and RETREAT (v1: _LIFT_Z_OFFSET)
    # Recovery (v4 options, off by default). max_retries > 0:
    #   - a missed grasp (object not raised lift_check_z at the end of LIFT) is retried at once, instead of
    #     carrying an empty hand through the rest of the sequence;
    #   - after every object has been attempted once, an object that is not in its goal (the per-object
    #     success term) and still reachable is picked again;
    #   each object at most max_retries times, and only while retry_min_steps are left in the round.
    # The demonstrations then contain recoveries, which the policy otherwise never sees.
    max_retries: int = 0
    lift_check_z: float = 0.03
    retry_min_steps: int = 700
    # The pull starts only as the object rises: full pull after lift_pull_after (m) of height, so the object
    # does not sweep a neighbour lying on the table toward the robot (0: pull from the start of the lift).
    lift_pull_after: float = 0.0
    # Damped, settled grasp (v5 options, off by default). The gains of the task (stiffness 80, damping 4) leave
    # the arm strongly underdamped: in v4 the hand hit the table at 0.33 m/s, rose 1-2 cm and swung around its
    # target with a period of about 100 steps, and the gripper closed above the knife in 65% of the first
    # grasps on the evaluation distribution.
    #   vel_damping > 0 (s): the remaining distance to the target is reduced by vel_damping times the hand's
    #     velocity before the step limits apply, i.e. the hand brakes before it arrives. This damps the arm without
    #     changing the simulated gains. The swing is slow (3.8 rad/s), so the velocity is low-pass filtered first;
    #     an unfiltered 60 Hz feedback makes the directions with little inertia oscillate. Only the velocity
    #     produced by the four proximal joints counts (see _proximal_hand_velocity);
    #   settle_steps > 0: the gripper closes only after the hand has moved less than settle_eps per step for this
    #     many steps within the tolerance (the same threshold, for stall_steps steps, tells a blocked approach);
    #   approach_tol > 0 (m): replaces the tolerance of APPROACH;
    #   hover_over_grasp: HOVER ends above the grasp point, not above the object's root, so the descent is vertical.
    vel_damping: float = 0.0
    settle_steps: int = 0
    settle_eps: float = 0.00015
    approach_tol: float = 0.0
    hover_over_grasp: bool = False
    # The grasp yaw is fixed when HOVER starts. The objects are dropped at the reset and may turn as they land, so
    # yaw_follow > 0 keeps the yaw of the first grasp up to date during the first yaw_follow steps of the episode.
    yaw_follow: int = 0
    yaw_jitter: float = 1.0  # factor on the random yaw offset of every grasp (v1: +-0.15 rad), which no policy can predict
    # Which object goes first (_first_object) is decided at this step of the episode: later than 0 when the decision
    # needs the objects at rest (they are dropped from a few centimetres at the reset and land within 10 steps).
    choose_after: int = 0
    # Disturbed demonstrations (off by default; the idea of DART, Laskey et al. 2017). A policy that sees the scene
    # through cameras misjudges positions, so its hand leaves the path; demonstrations that never leave it do not show
    # how to come back. disturb > 0 (m): the hand is led off its path by a smooth random offset, an Ornstein-Uhlenbeck
    # process with a correlation time of disturb_tau steps and a standard deviation drawn per episode from
    # U(0, disturb), half as large vertically. get_action still returns the undisturbed action, the correction from
    # wherever the hand is: record that one and step the simulation with ``executed_action``.
    # On the way to a piece the offset stays on: HOVER ends at the wrong place, and the descent starts with that error.
    # It fades out between disturb_high and disturb_low (m) above the grasp height, and in CARRY and LOWER between
    # disturb_far and disturb_near (m) of the target, so the grasps and placements themselves are not disturbed.
    disturb: float = 0.0
    disturb_tau: float = 40.0
    disturb_low: float = 0.012
    disturb_high: float = 0.040
    disturb_near: float = 0.02
    disturb_far: float = 0.08
    executed_action: torch.Tensor | None = None  # None: step with the action that get_action returned
    _carry_left: torch.Tensor | None = None  # distance to the end point of CARRY (carry_speed)
    # A descent that a policy can imitate (v6 options, off by default). The brake of v5 depends on the hand's velocity,
    # which a policy that observes joint positions cannot see. In v5's demonstrations the commanded height is 4-7 mm
    # ABOVE the hand while it brakes 5-19 mm over the grasp height, so a policy learns to hold the hand up there: it
    # stopped too high, closed on nothing and never recovered.
    #   guard_lead > 0 (m): in APPROACH the commanded height is always below the hand, by guard_lead plus guard_slope
    #     times the height above contact, whatever the velocity; the table stops the hand (gently, the lead is small);
    #     APPROACH ends when the hand has come to rest within 4 mm of its grasp height, or is blocked above it;
    #   guard_lower: the same rule in LOWER, with the height above the release height. v5 commands a hand that comes down
    #     with a piece upward in every frame between 1.7 and 2.5 cm above its release height;
    #   hover_speed > 0 (m per step): the ramp of HOVER is as long as its distance needs (at most the phase's minimum
    #     duration), so a second approach to the same piece does not wait above it;
    #   carry_speed > 0 (m per step): LIFT and CARRY follow a target that moves at this speed too. v5 aims at the end
    #     point at once, gets fast (23 cm/s) and is told to brake 3-8 cm before the goal, again because of its velocity.
    guard_lead: float = 0.0
    guard_slope: float = 0.0
    guard_lower: bool = False
    # carry_tol > 0 (m): replaces the tolerance of CARRY. A tolerance of a few millimetres makes the demonstrations wait
    # above the goal until the hand has stopped swinging, which again depends on something the policy does not see.
    carry_tol: float = 0.0
    hover_speed: float = 0.0
    carry_speed: float = 0.0
    # carry_chain: LIFT ends as soon as its target has reached the end point and the piece follows, and the target of CARRY
    # goes on from there. Without it the target waits for the hand and CARRY starts again at the hand's position, so
    # around the end of the lift the command is close to where the hand already is; policies stopped there and stayed.
    carry_chain: bool = False
    # lower_chain > 0 (m): CARRY ends as soon as its target has reached the end point and the hand is within this horizontal
    # distance of it, so the hand goes down while it covers the rest of the way. Without it the hand comes to rest above the
    # goal before it goes down (in the last 2 cm the command leads the hand by 0.7 cm for 20 steps), and the camera
    # policy of the instructed pick stopped there and stayed. Use it with lower_xy_delta, or the descent takes over.
    lower_chain: float = 0.0
    # release_xy_tol > 0 (m): LOWER also ends when the hand is at the release height and within this horizontal distance of the
    # goal. The 8 mm of PHASES are for the plate's sides; above a box of 22 x 31 cm a hand that was 1 cm off did not let
    # go, went on down to the floor of the box and waited there (one episode in four).
    release_xy_tol: float = 0.0
    # Early closings to recover from (recording only). slip_prob: chance per approach that the executed gripper closes
    # slip_low to slip_high (m) above contact, where there is nothing to hold, and that the hand then rises with the
    # closed gripper for up to slip_rise steps. The recorded action stays the right one for the state: go on descending
    # with open fingers; once they have closed, open them, return above the piece and descend again.
    slip_prob: float = 0.0
    slip_low: float = 0.008
    slip_high: float = 0.035
    slip_close: int = 20
    slip_rise: int = 80

    # ---- bookkeeping ---------------------------------------------------------------------------
    def setup(self, env) -> None:
        super().setup(env)
        n, dev = env.num_envs, env.device
        self._obj = torch.zeros(n, dtype=torch.long, device=dev)
        self._phase = torch.full((n,), HOVER, dtype=torch.long, device=dev)
        self._t = torch.zeros(n, dtype=torch.long, device=dev)
        self._err = torch.zeros(n, device=dev)
        self._err_xy = torch.zeros(n, device=dev)
        self._over = torch.zeros(n, device=dev)  # height of the hand above its target
        self._round_steps = 0
        self._latched = None
        self._stall = torch.zeros(n, dtype=torch.long, device=dev)
        self._still = torch.zeros(n, dtype=torch.long, device=dev)
        self._prev_ee = None
        k = len(self.OBJECTS)
        self._attempted = torch.zeros(n, k, dtype=torch.bool, device=dev)
        self._attempted[:, 0] = True
        self._retries = torch.zeros(n, k, dtype=torch.long, device=dev)
        self._obj_ok = torch.zeros(n, k, dtype=torch.bool, device=dev)
        self._obj_reach = torch.ones(n, k, dtype=torch.bool, device=dev)
        self._lifted = torch.ones(n, dtype=torch.bool, device=dev)
        self._env_steps = torch.zeros(n, dtype=torch.long, device=dev)  # steps since the env's own start
        self._rise = torch.zeros(n, dtype=torch.bool, device=dev)  # HOVER starts with a vertical move (take_over)
        self._hand_vel = None  # filtered hand velocity (vel_damping)
        self._choose_first = torch.ones(n, dtype=torch.bool, device=dev)  # ask _first_object at the env's next step
        self._grasp_free = torch.ones(n, dtype=torch.bool, device=dev)  # the current grasp avoids the other pieces
        self._offset = torch.zeros(n, 3, device=dev)  # disturbance of the hand target and its std per env
        self._offset_std = torch.zeros(n, 1, device=dev)
        self._offset_gen = torch.Generator(device=dev).manual_seed(int(getattr(env.cfg, "seed", None) or 0) + 7919)
        self._ramp_steps = torch.full((n,), self.PHASES[HOVER][0], dtype=torch.long, device=dev)  # steps of the current phase's ramp
        self._slip_h = torch.full((n,), -1.0, device=dev)  # height above contact of the planned early closing (< 0: none)
        self._slip_t = torch.zeros(n, dtype=torch.long, device=dev)  # step of the early closing (0: none going on)
        self._slip_len = torch.zeros(n, dtype=torch.long, device=dev)
        self._slip_z = torch.zeros(n, device=dev)  # hand height where it began
        self._height = torch.ones(n, device=dev)  # hand above its grasp height in APPROACH
        self._fingers_open = torch.ones(n, dtype=torch.bool, device=dev)
        self.slips = torch.zeros(n, dtype=torch.long, device=dev)  # early closings in this episode

    def reset_envs(self, env, env_ids) -> None:
        """Restart the sequence of the given envs only (asynchronous recording, generate.py --async_reset)."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._phase.device)
        for buf in (self._obj, self._t, self._err, self._err_xy, self._stall, self._still, self._retries, self._env_steps):
            buf[ids] = 0
        self._phase[ids] = HOVER
        self._slip_h[ids], self._slip_t[ids], self.slips[ids] = -1.0, 0, 0
        self._rise[ids] = False
        self._choose_first[ids] = True
        if self._hand_vel is not None:
            self._hand_vel[ids] = 0.0
        self._attempted[ids] = False
        self._attempted[ids, 0] = True
        self._obj_ok[ids] = False
        self._obj_reach[ids] = True
        self._lifted[ids] = True
        self._draw_disturbance(ids)
        if self._latched is not None:  # the other latches are set again when their phase starts
            j = self._latched["jitter"]
            j[:, ids] = torch.empty(j.shape[0], len(ids), device=j.device).uniform_(*self.m._GRIPPER_DOWN_YAW_OFFSET_RANGE)

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "_phase"):
            self._obj.zero_()
            self._phase.fill_(HOVER)
            self._t.zero_()
            self._err.zero_()
            self._err_xy.zero_()
            self._stall.zero_()
            self._still.zero_()
            self._attempted.zero_()
            self._attempted[:, 0] = True
            self._retries.zero_()
            self._obj_ok.zero_()
            self._obj_reach.fill_(True)
            self._lifted.fill_(True)
            self._env_steps.zero_()
            self._rise.zero_()
            self._choose_first.fill_(True)
            self._slip_h.fill_(-1.0)
            self._slip_t.zero_()
            self.slips.zero_()
            self._draw_disturbance(slice(None))
        self._round_steps = 0
        self._latched = None
        self._prev_ee = None
        self._hand_vel = None

    @property
    def is_episode_done(self) -> bool:
        return bool((self._phase == DONE).all().item()) or self._round_steps >= self.MAX_ROUND_STEPS

    def advance(self) -> None:
        self._round_steps += 1
        self._env_steps += 1
        self._t += 1
        nxt = torch.zeros_like(self._phase, dtype=torch.bool)
        for ph, (tmin, tmax, tol) in self.PHASES.items():
            mask = self._phase == ph
            if tol is None:
                done = self._t >= tmin
            else:
                own = {APPROACH: self.approach_tol, CARRY: self.carry_tol}.get(ph, 0.0)
                arrived = self._err < (own if own > 0 else tol)
                if ph == HOVER and self.hover_speed > 0:
                    nxt |= mask & (((self._t >= self._ramp_steps) & arrived & self._fingers_open) | (self._t >= tmax))
                    continue
                if ph in (LIFT, CARRY) and self.carry_speed > 0:
                    if ph == LIFT and self.carry_chain:
                        arrived = arrived | self._lifted
                    if ph == CARRY and self.lower_chain > 0:
                        arrived = arrived | (self._err_xy < self.lower_chain)
                    nxt |= mask & (((self._t >= self._ramp_steps) & arrived) | (self._t >= tmax))
                    continue
                if ph == APPROACH:
                    if self.guard_lead > 0:
                        arrived = ((self._height < 0.004) & (self._still >= self.settle_steps)) | (self._still >= self.stall_steps)
                    elif self.settle_steps > 0:
                        arrived = (arrived & (self._still >= self.settle_steps)) | (self._still >= self.stall_steps)
                    else:
                        arrived = arrived | (self._stall >= self.stall_steps)
                elif ph == LOWER:
                    stalled = self._stall >= self.stall_steps
                    if self.stall_xy_tol > 0:
                        stalled = stalled & (self._err_xy < self.stall_xy_tol)
                    arrived = arrived | stalled
                    if self.release_xy_tol > 0:
                        arrived = arrived | ((self._over < 0.004) & (self._err_xy < self.release_xy_tol))
                done = ((self._t >= tmin) & arrived) | (self._t >= tmax)
            nxt |= mask & done
        nxt &= self._slip_t == 0  # the sequence goes on after an early closing
        last_phase = nxt & (self._phase == RETREAT)
        if self.max_retries > 0:
            nxt, last_phase = self._advance_with_retries(nxt, last_phase)
        else:
            next_obj = last_phase & (self._obj + 1 < len(self.OBJECTS))
            finished = last_phase & ~next_obj
            self._obj = torch.where(next_obj, self._obj + 1, self._obj)
            self._phase = torch.where(nxt & ~last_phase, self._phase + 1, self._phase)
            self._phase = torch.where(next_obj, torch.full_like(self._phase, HOVER), self._phase)
            self._phase = torch.where(finished, torch.full_like(self._phase, DONE), self._phase)
        self._t = torch.where(nxt, torch.zeros_like(self._t), self._t)
        self._stall = torch.where(nxt, torch.zeros_like(self._stall), self._stall)
        self._still = torch.where(nxt, torch.zeros_like(self._still), self._still)
        self._episode_done = self.is_episode_done

    def _advance_with_retries(self, nxt: torch.Tensor, last_phase: torch.Tensor):
        """Phase transitions with recovery (see max_retries). Returns the updated (nxt, last_phase)."""
        n, k = self._attempted.shape
        idx = torch.arange(n, device=self._phase.device)
        cur = self._obj.clamp(max=k - 1)
        time_left = self._env_steps + self.retry_min_steps < self.MAX_ROUND_STEPS  # per env
        cur_retries = self._retries[idx, cur]
        missed = nxt & (self._phase == LIFT) & ~self._lifted
        regrasp = missed & (cur_retries < self.max_retries) & time_left
        regrasp = regrasp & (self._grasp_free | self._attempted.all(dim=1))  # blocked by a neighbour: move that one first
        skip = missed & ~regrasp  # do not carry an empty hand: go on with the next object
        end_obj = last_phase | skip
        # next object: the first one not attempted yet, else a reachable one that is not in its goal
        todo_first = ~self._attempted
        can_retry = ~self._obj_ok & self._obj_reach & (self._retries < self.max_retries) & time_left.unsqueeze(1)
        order = torch.arange(k, device=idx.device).expand(n, k)
        big = torch.full_like(order, k)
        first_new = torch.where(todo_first, order, big).min(dim=1).values
        first_retry = torch.where(can_retry, order, big).min(dim=1).values
        any_new = first_new < k
        choice = torch.where(any_new, first_new, first_retry)
        has_next = end_obj & (choice < k)
        finished = end_obj & ~has_next
        is_retry = has_next & ~any_new
        nxt_obj = choice.clamp(max=k - 1)
        self._retries[idx[regrasp], cur[regrasp]] += 1
        self._retries[idx[is_retry], nxt_obj[is_retry]] += 1
        self._attempted[idx[has_next], nxt_obj[has_next]] = True
        self._obj = torch.where(has_next, nxt_obj, self._obj)
        advance = nxt & ~end_obj & ~regrasp
        self._phase = torch.where(advance, self._phase + 1, self._phase)
        self._phase = torch.where(has_next | regrasp, torch.full_like(self._phase, HOVER), self._phase)
        self._phase = torch.where(finished, torch.full_like(self._phase, DONE), self._phase)
        return nxt, last_phase

    def take_over(self, env, env_ids) -> torch.Tensor:
        """Continue the given envs from the scene as it is now (corrective demonstrations: a policy has been
        driving and the state machine finishes the task). A held object is carried on; otherwise the hand first
        rises vertically and picks the first object that is not in its goal. Returns, per env in ``env_ids``,
        whether anything is left to do."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._phase.device)
        self.reset_envs(env, ids)
        ok, reach = (x[ids] for x in self._object_goals(env))
        held = self._held(env)[ids] & ~ok
        todo = (~ok & reach) | held
        k = ok.shape[1]
        order = torch.arange(k, device=ids.device).expand_as(ok)
        first = torch.where(todo, order, torch.full_like(order, k)).min(dim=1).values.clamp(max=k - 1)
        carrying = held.any(dim=1)
        obj = torch.where(carrying, held.long().argmax(dim=1), first)
        self._obj[ids] = obj
        self._attempted[ids] = ok | ~reach
        self._attempted[ids, obj] = True
        self._phase[ids] = torch.where(carrying, torch.full_like(obj, CARRY), torch.full_like(obj, HOVER))
        self._rise[ids] = ~carrying
        self._choose_first[ids] = todo.all(dim=1) & ~carrying & (self.choose_after > 0)
        return todo.any(dim=1)

    def _first_object(self, env) -> torch.Tensor | None:
        """Per env, the index of the object to pick first; None keeps the fixed order."""
        return None

    def _pull_scale(self, env) -> torch.Tensor | float:
        """Factor on lift_pull per env (subclasses may make it depend on the object)."""
        return 1.0

    def _held(self, env) -> torch.Tensor:
        """(num_envs, objects): the object is off its support and near the hand; subclasses define it."""
        raise NotImplementedError(f"{type(self).__name__} does not define _held, needed by take_over")

    def _object_goals(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        """(ok, reachable) per env and object, for the retries; subclasses define the goal."""
        k = len(self.OBJECTS)
        ok = torch.zeros(env.num_envs, k, dtype=torch.bool, device=env.device)
        return ok, torch.ones_like(ok)

    # ---- per-env object data -------------------------------------------------------------------
    def _gather(self, env, attr: str) -> torch.Tensor:
        stacked = torch.stack([getattr(env.scene[n].data, attr) for n in self.OBJECTS])  # (K, n, d)
        idx = self._obj.clamp(max=len(self.OBJECTS) - 1)
        return stacked[idx, torch.arange(env.num_envs, device=env.device)]

    def _per_obj(self, values, env) -> torch.Tensor:
        """Per-env value of a per-object table (list over self.OBJECTS of scalars or tuples)."""
        t = torch.tensor(values, device=env.device, dtype=torch.float32)
        return t[self._obj.clamp(max=len(self.OBJECTS) - 1)]

    # ---- control ------------------------------------------------------------------------------
    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        n, dev = env.num_envs, env.device
        ee = self._ee_pos_w(robot)
        ask = self._choose_first & (self._env_steps >= self.choose_after)
        if bool(ask.any()):
            first = self._first_object(env)
            if first is not None:
                ids = torch.nonzero(ask).flatten()
                self._obj[ids] = first[ids]
                self._attempted[ids] = False
                self._attempted[ids, first[ids]] = True
            self._choose_first &= ~ask
        obj_pos = self._gather(env, "root_pos_w")
        obj_quat = self._gather(env, "root_quat_w")
        if self._latched is None:
            k = len(self.OBJECTS)
            self._latched = {
                "start_ee": ee.clone(), "lift": ee.clone(), "in_hand": torch.zeros_like(ee), "hold": ee.clone(),
                "yaw": torch.zeros(n, device=dev),
                "jitter": torch.empty(k, n, device=dev).uniform_(*self.m._GRIPPER_DOWN_YAW_OFFSET_RANGE),
            }
        lat = self._latched
        if bool(self._rise.any()):  # vertical part of HOVER after a take-over; then HOVER starts afresh from there
            top = obj_pos[:, 2] + self.m._HOVER_Z_OFFSET - 0.04
            risen = self._rise & ((ee[:, 2] >= top) | (self._t > 150) | (self._phase != HOVER))
            self._rise &= ~risen
            self._t[risen & (self._phase == HOVER)] = 0
        first = self._t == 0
        hov = first & (self._phase == HOVER)
        lat["start_ee"][hov] = ee[hov]
        if self.max_retries > 0:
            if "obj_z0" not in lat:
                lat["obj_z0"] = obj_pos[:, 2].clone()
            lat["obj_z0"][hov] = obj_pos[hov, 2]
            self._lifted = obj_pos[:, 2] > lat["obj_z0"] + self.lift_check_z
            self._obj_ok, self._obj_reach = self._object_goals(env)
        yaw = self._grasp_yaw(env, obj_quat) + self.yaw_jitter * lat["jitter"][self._obj.clamp(max=len(self.OBJECTS) - 1), torch.arange(n, device=dev)]
        follow = hov | ((self._phase == HOVER) & (self._env_steps <= self.yaw_follow)) if self.yaw_follow > 0 else hov
        lat["yaw"][follow] = yaw[follow]
        lift = first & (self._phase == LIFT)
        if "lift0" not in lat:
            lat["lift0"] = ee.clone()
        lat["lift0"][lift] = ee[lift]
        lift_tgt = lat["lift0"] + torch.tensor([0.0, 0.0, self.lift_z if self.lift_z > 0 else self.m._LIFT_Z_OFFSET], device=dev)
        if self.lift_pull > 0:
            toward = robot.data.root_pos_w[:, :2] - lat["lift0"][:, :2]
            toward = toward / torch.linalg.norm(toward, dim=-1, keepdim=True).clamp_min(1e-6)
            frac = torch.ones(n, device=dev)
            if self.lift_pull_after > 0:
                frac = torch.clamp((ee[:, 2] - lat["lift0"][:, 2]) / self.lift_pull_after, 0.0, 1.0)
            pull = self.lift_pull * frac * self._pull_scale(env)
            lift_tgt[:, :2] += pull.unsqueeze(1) * toward
        in_lift = self._phase == LIFT
        lat["lift"][in_lift] = lift_tgt[in_lift]
        carry0 = first & (self._phase == CARRY)
        lat["in_hand"][carry0] = (ee - obj_pos)[carry0]
        if self._prev_ee is not None:
            moved = torch.linalg.norm(ee - self._prev_ee, dim=1)
            self._stall = torch.where(moved < self.stall_eps, self._stall + 1, torch.zeros_like(self._stall))
            self._still = torch.where(moved < self.settle_eps, self._still + 1, torch.zeros_like(self._still))
        self._prev_ee = ee.clone()

        place = self._place_point(env)  # (n, 3): where the object should end up (xy) and the surface (z)
        # The grasp anchor is latched when the approach starts: chasing an object the fingers push
        # moved a toy block 12 cm in a traced episode.
        anchor_now = self._grasp_anchor(env, robot, obj_pos)
        if "anchor" not in lat:
            lat["anchor"] = anchor_now.clone()
        app0 = first & (self._phase == APPROACH)
        lat["anchor"][app0] = anchor_now[app0]
        pre = self._phase < APPROACH
        lat["anchor"][pre] = anchor_now[pre]
        anchor = lat["anchor"]
        hover_xyz = anchor if self.hover_over_grasp else obj_pos
        above = self._above(hover_xyz, self.m._HOVER_Z_OFFSET)
        if self.hover_speed > 0:
            way = torch.linalg.norm(above - lat["start_ee"], dim=1) / self.hover_speed
            self._ramp_steps[hov] = way.clamp(20, self.PHASES[HOVER][0]).long()[hov]
            self._ramp_steps[self._rise] = self.PHASES[HOVER][0]  # not before the vertical part is over
            self._fingers_open = robot.data.joint_pos[:, -2:].sum(dim=1) > 0.07
        else:
            self._ramp_steps[hov] = self.PHASES[HOVER][0]
        alpha = alpha_now(self._t, self._ramp_steps)
        hover = (1 - alpha) * lat["start_ee"] + alpha * above
        if bool(self._rise.any()):
            up = lat["start_ee"].clone()
            up[:, 2] = torch.maximum(up[:, 2], obj_pos[:, 2] + self.m._HOVER_Z_OFFSET)
            hover = torch.where(self._rise.unsqueeze(1), up, hover)
        carry = self._above(place, self.carry_z if self.carry_z > 0 else self.m._LIFT_Z_OFFSET)
        carry[:, :2] += lat["in_hand"][:, :2]
        lower = place.clone()
        lower[:, :2] += lat["in_hand"][:, :2]
        lower[:, 2] += self._release_hand_z(env)
        if self.carry_speed > 0:  # move the targets of LIFT and CARRY from where the phase began to its end point
            end = torch.where(in_lift.unsqueeze(1), lat["lift"], carry)
            if "ramp0" not in lat:
                lat["ramp0"] = ee.clone()
            begin = lift | carry0
            lat["ramp0"][begin] = ee[begin]
            if self.carry_chain:
                lat["ramp0"][carry0] = lat["lift"][carry0]
            self._ramp_steps[begin] = (torch.linalg.norm(end - lat["ramp0"], dim=1) / self.carry_speed).clamp_min(20).long()[begin]
            moving = lat["ramp0"] + alpha_now(self._t, self._ramp_steps) * (end - lat["ramp0"])
            self._carry_left = torch.linalg.norm(ee - carry, dim=1)
            lat["lift"][in_lift] = moving[in_lift]
            carry = torch.where((self._phase == CARRY).unsqueeze(1), moving, carry)
        targets = {
            HOVER: hover,
            APPROACH: self._approach_target(env, anchor),
            CLOSE: self._close_target(env, anchor),
            LIFT: lat["lift"],
            CARRY: carry,
            LOWER: lower,
            RELEASE: lat["hold"],
            RETREAT: self._above(place, self.carry_z if self.carry_z > 0 else self.m._LIFT_Z_OFFSET),
            DONE: lat["hold"],
        }
        target = torch.zeros_like(ee)
        for ph, tgt in targets.items():
            mask = self._phase == ph
            target[mask] = tgt[mask]
        closed = (self._phase >= CLOSE) & (self._phase <= LOWER)
        gripper = torch.where(closed, self.m._GRIPPER_CLOSE, self.m._GRIPPER_OPEN).to(ee.dtype).unsqueeze(1)
        self._err = torch.linalg.norm(ee - target, dim=1)
        self._err_xy = torch.linalg.norm((ee - target)[:, :2], dim=1)
        self._over = (ee - target)[:, 2]
        holding = (self._phase == LOWER) | (self._phase == RETREAT)
        lat["hold"][holding] = ee[holding]

        roll = torch.full((n,), self.m._GRIPPER_DOWN_ROLL_W, device=dev)
        pitch = torch.full((n,), self.m._GRIPPER_DOWN_PITCH_W, device=dev)
        quat = quat_from_euler_xyz(roll, pitch, lat["yaw"])
        max_delta = torch.full((n,), self.m._MAX_CARTESIAN_DELTA, device=dev)
        max_delta[self._phase == LOWER] = self.lower_max_delta
        xy_delta = None
        if self.lower_xy_delta > 0:
            xy_delta = torch.where(self._phase == LOWER, torch.full((n,), self.lower_xy_delta, device=dev), torch.zeros(n, device=dev))
        lead = None  # vertical command relative to the hand, for the envs in a guarded descent (nan: none)
        if self.guard_lead > 0:
            self._height = ee[:, 2] - self._approach_target(env, anchor)[:, 2]
            lead = -(self.guard_lead + self.guard_slope * self._height.clamp_min(0.0))
            lead = torch.where(self._phase == APPROACH, lead, torch.full_like(lead, torch.nan))
            if self.guard_lower:
                down = -(self.guard_lead + self.guard_slope * (ee[:, 2] - lower[:, 2]).clamp_min(0.0))
                lead = torch.where(self._phase == LOWER, down, lead)
        action = self._ik_action(env, target, quat, gripper, max_delta, xy_delta, lead=lead)
        if self.disturb > 0:
            push = self._disturbance(ee, target)
            led = target + push
            self.executed_action = self._ik_action(env, led, quat, gripper, max_delta, xy_delta, again=True,
                                                   lead=None if lead is None else lead + push[:, 2])
            self._err = torch.where(self._phase == HOVER, torch.linalg.norm(ee - led, dim=1), self._err)
        if self.slip_prob > 0:
            self._slip(env, ee, app0, action, quat, max_delta)
        return action

    def _slip(self, env, ee, app0, action, quat, max_delta) -> None:
        """Early closings (see slip_prob): plan them when an approach starts, and replace the executed action while one lasts."""
        gen, dev, n = self._offset_gen, ee.device, len(ee)
        u = torch.rand((n, 3), generator=gen, device=dev)
        planned = self.slip_low + (self.slip_high - self.slip_low) * u[:, 1]
        self._slip_h[app0] = torch.where(u[:, 0] < self.slip_prob, planned, torch.full_like(planned, -1.0))[app0]
        height = ee[:, 2] - self._approach_target(env, self._latched["anchor"])[:, 2]
        begin = (self._phase == APPROACH) & (self._slip_t == 0) & (self._slip_h > 0) & (height < self._slip_h)
        self._slip_len[begin] = (self.slip_close + u[:, 2] * self.slip_rise).long()[begin]
        self._slip_z[begin] = ee[begin, 2]
        self._slip_h[begin] = -1.0
        self.slips += begin
        self._slip_t += begin | (self._slip_t > 0)
        self._slip_t[self._slip_t > self._slip_len] = 0
        on = self._slip_t > 0
        if self.disturb <= 0:
            self.executed_action = action.clone()
        if not bool(on.any()):
            return
        wrong = ee.clone()  # the hand stays where the fingers close, then rises
        wrong[:, 2] = torch.where(self._slip_t <= self.slip_close, self._slip_z, self._slip_z + 0.10)
        close = torch.full((n, 1), self.m._GRIPPER_CLOSE, device=dev, dtype=ee.dtype)
        faulty = self._ik_action(env, wrong, quat, close, max_delta, again=True)
        self.executed_action = torch.where(on.unsqueeze(1), faulty, self.executed_action)
        # as soon as the fingers have closed, the right thing to do is to open them and start again from above
        width = env.scene["robot"].data.joint_pos[:, -2:].sum(dim=1)
        again = on & (self._phase == APPROACH) & (width < 0.06)
        self._phase[again] = HOVER
        self._t[again] = -1  # advance() makes it 0: HOVER starts at the next step
        self._still[again], self._stall[again] = 0, 0
        self._rise[again] = True

    def _draw_disturbance(self, ids) -> None:
        """New episode in the given envs: no offset yet, and a new standard deviation."""
        self._offset[ids] = 0.0
        if self.disturb > 0:
            u = torch.rand(self._offset_std.shape, generator=self._offset_gen, device=self._offset_std.device)
            self._offset_std[ids] = self.disturb * u[ids]

    def _disturbance(self, ee: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """(n, 3) offset of the hand target in this step."""
        keep = 1.0 - 1.0 / self.disturb_tau
        eps = torch.randn(self._offset.shape, generator=self._offset_gen, device=self._offset.device)
        self._offset = keep * self._offset + (1.0 - keep**2) ** 0.5 * self._offset_std * eps
        ph = self._phase
        gate = ((ph == HOVER) & ~self._rise).to(ee.dtype)
        above = torch.clamp((ee[:, 2] - target[:, 2] - self.disturb_low) / (self.disturb_high - self.disturb_low), 0.0, 1.0)
        gate = torch.where(ph == APPROACH, above, gate)
        away = torch.linalg.norm(ee - target, dim=1)
        if self._carry_left is not None:  # with carry_speed the target of CARRY moves along; what counts is its end point
            away = torch.where(ph == CARRY, self._carry_left, away)
        away = torch.clamp((away - self.disturb_near) / (self.disturb_far - self.disturb_near), 0.0, 1.0)
        gate = torch.where((ph == CARRY) | (ph == LOWER), away, gate)
        return gate.unsqueeze(1) * self._offset * torch.tensor([1.0, 1.0, 0.5], device=ee.device)

    def _approach_target(self, env, anchor: torch.Tensor) -> torch.Tensor:
        return self._above(anchor, self.m._GRASP_Z_OFFSET)

    @staticmethod
    def _above(p: torch.Tensor, dz: float) -> torch.Tensor:
        out = p.clone()
        out[:, 2] += dz
        return out

    @staticmethod
    def _proximal_hand_velocity(jac: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """(n, 3) hand velocity due to joints 1-4 if the wrist kept the hand's orientation meanwhile."""
        j_vp, j_vw, j_op, j_ow = jac[:, :3, :4], jac[:, :3, 4:], jac[:, 3:, :4], jac[:, 3:, 4:]
        reg = 1e-3 * torch.eye(3, device=jac.device, dtype=jac.dtype)
        wrist = j_ow.transpose(1, 2) @ torch.linalg.solve(j_ow @ j_ow.transpose(1, 2) + reg, j_op)  # wrist motion per proximal motion
        return ((j_vp - j_vw @ wrist) @ qd[:, :4].unsqueeze(-1)).squeeze(-1)

    def _ik_action(self, env, target_pos_w, target_quat_w, gripper, max_delta, xy_delta=None, again=False, lead=None) -> torch.Tensor:
        """``again``: a second action for the same step, so the velocity filter is not advanced. ``lead`` (n,): commanded
        height relative to the hand where it is not nan, instead of the one that follows from the target."""
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_inv = quat_inv(robot.data.root_quat_w)
        d = quat_apply(root_quat_inv, target_pos_w - root_pos_w) - quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        jac = self._ee_jacobian_root(robot)
        if self.vel_damping > 0 and again:
            d = d - self.vel_damping * self._hand_vel
        elif self.vel_damping > 0:
            v = self._proximal_hand_velocity(jac, robot.data.joint_vel[:, self._arm_joint_ids])
            # filter coefficient 1 / (1 + vel_damping * stiffness / damping): stable for a direction without inertia
            j0 = self._arm_joint_ids[0]
            alpha = 1.0 / (1.0 + self.vel_damping * float(robot.data.default_joint_stiffness[0, j0] / robot.data.default_joint_damping[0, j0]))
            self._hand_vel = alpha * v if self._hand_vel is None else self._hand_vel + alpha * (v - self._hand_vel)
            d = d - self.vel_damping * self._hand_vel
        if lead is not None:  # the robot base is only rotated about z, so the root frame's z is the world vertical
            d = torch.cat([d[:, :2], torch.where(torch.isnan(lead), d[:, 2], lead).unsqueeze(1)], dim=1)
        norm = torch.linalg.norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
        d_joint = d * torch.clamp(max_delta.unsqueeze(1) / norm, max=1.0)
        if xy_delta is not None:
            # the robot base is only rotated about z, so the root frame's z is the world vertical
            sep = (xy_delta > 0).unsqueeze(1)
            nxy = torch.linalg.norm(d[:, :2], dim=-1, keepdim=True).clamp_min(1e-6)
            dxy = d[:, :2] * torch.clamp(xy_delta.unsqueeze(1) / nxy, max=1.0)
            dz = d[:, 2:3].clamp(-max_delta.unsqueeze(1), max_delta.unsqueeze(1))
            d_joint = torch.where(sep, torch.cat([dxy, dz], dim=-1), d_joint)
        d = d_joint
        dq_w = self.m._shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        drot = self.m._clamp_delta(quat_apply(root_quat_inv, axis_angle_from_quat(dq_w)), self.m._MAX_ROT_DELTA)
        pose_delta = torch.cat([d, drot], dim=-1).unsqueeze(-1)
        jac_t = jac.transpose(1, 2)
        lam = (self.m._IK_DLS_LAMBDA**2) * torch.eye(jac.shape[1], device=jac.device, dtype=jac.dtype)
        jac_pinv = jac_t @ torch.inverse(jac @ jac_t + lam)
        dq = (jac_pinv @ pose_delta).squeeze(-1)
        q = self._arm_joint_pos(robot)
        if self.nullspace_gain > 0:
            null = torch.eye(jac.shape[2], device=jac.device, dtype=jac.dtype) - jac_pinv @ jac
            q_rest = self._rest_joint_pos[:, self._arm_joint_ids]
            dq = dq + (null @ (self.nullspace_gain * (q_rest - q)).unsqueeze(-1)).squeeze(-1)
        return torch.cat([self._clamp_arm_joint_pos(robot, q + dq), gripper], dim=-1)


# ------------------------------------------------------------------------------------------------
class CutleryArrangementStateMachineV2(_GatedPickPlace, cut.CutleryArrangementStateMachine):
    m = cut
    OBJECTS = cut._PICK_ORDER  # (knife, fork), as v1
    PHASES = {
        HOVER: (120, 400, 0.010),
        APPROACH: (20, 300, 0.004),
        CLOSE: (20, 20, None),
        LIFT: (30, 250, 0.015),
        CARRY: (30, 400, 0.004),
        LOWER: (15, 250, 0.004),
        RELEASE: (20, 20, None),
        RETREAT: (40, 40, None),
    }
    MAX_ROUND_STEPS = 2300  # 38.3 s, below the 40 s evaluation episode
    place_offset: float = 0.12  # the centre of the evaluation square (v1: 0.10; both 94.5% in the probe)
    release_hand_z: float = 0.105  # hand above the plate root when releasing (v1 pushes to 0.09, into the table)
    table_z: float = 0.0  # see _table_z
    PLACE_X_SIGNS = (+1.0, -1.0)  # knife -> +x of the plate, fork -> -x (as v1)

    def _grasp_yaw(self, env, obj_quat):
        base = cut._yaw_from_quat_wxyz(obj_quat)
        base = torch.where(self._obj == 0, torch.zeros_like(base), base)  # v1: the knife uses a fixed heading
        return base + cut._GRASP_YAW_OFFSET

    def _grasp_anchor(self, env, robot, obj_pos):
        retreat = self._per_obj([cut._GRASP_RETREAT_PER_OBJECT.get(o, 0.0) for o in self.OBJECTS], env)
        out = obj_pos.clone()
        delta = out[:, :2] - robot.data.root_pos_w[:, :2]
        out[:, :2] -= retreat.unsqueeze(1) * delta / torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
        return out

    def _close_target(self, env, anchor):
        return self._above(anchor, cut._GRASP_Z_OFFSET)  # v1 holds the approach height while closing

    def _place_point(self, env):
        place = env.scene[cut._PLATE_NAME].data.root_pos_w.clone()
        place[:, 2] = self._table_z(env)
        place[:, 0] += self._per_obj(list(self.PLACE_X_SIGNS), env) * self.place_offset
        return place

    def _table_z(self, env) -> torch.Tensor:
        """Height of the table top per env; by default the plate's root, which rests on it (v5: a constant, because
        a fork that slides under the plate raises it by 1 cm)."""
        if self.table_z > 0:
            return env.scene.env_origins[:, 2] + self.table_z
        return env.scene[cut._PLATE_NAME].data.root_pos_w[:, 2]

    def _release_hand_z(self, env):
        return self.release_hand_z

    def success_mask(self, env) -> torch.Tensor:
        """Evaluation term (eval/cutlery_arrangement_eval.py): side_offset 0.12, half_size 0.05."""
        plate = env.scene[cut._PLATE_NAME].data.root_pos_w[:, :2]
        fork = env.scene[cut._FORK_NAME].data.root_pos_w[:, :2] - plate
        knife = env.scene[cut._KNIFE_NAME].data.root_pos_w[:, :2] - plate
        fork_t = torch.tensor([-0.12, 0.0], device=env.device)
        knife_t = torch.tensor([0.12, 0.0], device=env.device)
        return torch.all(torch.abs(fork - fork_t) <= 0.05, dim=1) & torch.all(torch.abs(knife - knife_t) <= 0.05, dim=1)


class CutleryArrangementStateMachineV3(CutleryArrangementStateMachineV2):
    """v2 with the fixes found in the widened-area probe.

    - Placement: while lowering, the horizontal correction has its own step budget (lower_xy_delta), and a
      stall ends the lowering only within stall_xy_tol of the target. In v2 the hand drifted about 5 cm
      sideways while descending and released as soon as the fork touched the table: 95 of 256 widened-area
      episodes ended with the fork outside its square.
    - Far objects: the lift is 10 cm instead of 20 cm and pulls the hand 6 cm toward the robot base, and a
      null-space term (gain 0.05) keeps the arm near its rest posture. In v2 the carry from a knife beyond
      y 3.20 became unstable (hand thrown 40 cm off, knife dropped).
    """

    lower_xy_delta = 0.006
    stall_xy_tol = 0.006
    lift_z = 0.10
    lift_pull = 0.06
    nullspace_gain = 0.05


class CutleryArrangementStateMachineV4(CutleryArrangementStateMachineV3):
    """v3 with recovery and grasps that avoid the other piece.

    - A grasp that did not raise the piece is retried at once; after both pieces have been handled, a piece
      outside its square is picked again (each piece at most max_retries times).
    - A piece may have been pushed or turned, so the grasp point is fixed in the piece's own frame (2.5 cm from
      its root toward its long side, the same point as v1's 2.5 cm retreat at the start pose) and the grasp
      yaw follows the piece modulo pi (a parallel gripper grasps the same at yaw and yaw + pi).
    - With the other piece lying alongside, the open gripper (8 cm) reaches around both and carries them
      together to one side, and a retry does the same. The grasp point therefore moves along the piece to the
      nearest stretch where the other piece is not between or under the fingers; the placement is object-centred
      and does not depend on where the piece is held.
    - The hand stops 0.115 m above the table, where the finger tips just touch it, instead of being pressed into
      it (v1-v3). A tip that enters the table's collision shape by 1-2 mm is held down with 100-500 N and the arm
      cannot move for the rest of the phase, so demonstrations must not teach the policy to push on the table.
    """

    max_retries = 2
    GRASP_ALONG = {"knife": 0.025, "fork": -0.025}  # m along the piece's local y axis
    hand_z_table: float = 0.115  # hand above the table top (the plate's root); the tips touch it at 0.112
    release_hand_z = 0.115
    # extents along local y (m, from the USD meshes) and half widths of the pieces
    EXTENT = {"knife": (-0.04, 0.13), "fork": (-0.15, 0.05)}
    HALF_WIDTH = {"knife": 0.010, "fork": 0.015}
    FINGER_ALONG = 0.013  # half length of a finger pad along the piece, with margin
    FINGER_ACROSS = 0.055  # open finger (4 cm from the grasp centre) plus its thickness and margin
    END_MARGIN = 0.015  # keep the pads on the piece
    ACROSS_OFFSETS = (0.0,)  # m, sideways offsets of the hand to try
    ACROSS_COST = 2.0  # a sideways offset counts this much more than a shift along the piece
    free_first = False  # pick the fork first when it blocks the knife (and only then)
    top_first_dz: float = 0.0  # > 0 (m, needs free_first): a piece raised this much above its flat height lies on the
    # other one and is picked first
    FLAT_Z = {"knife": 0.0036, "fork": -0.0037}  # root height of a piece lying flat, relative to the plate's root
    clear_goal_first = False  # needs free_first: a piece lying where the other one will be put is picked first
    axis_yaw = False  # see _piece_yaw
    fork_pull: float = 1.0  # factor on lift_pull for the fork, whose handle often ends at the plate's rim
    GOAL_HALF = 0.05  # the evaluation square's half size
    REACH_M = 0.85  # horizontal distance from the robot base within which a retry is attempted

    def _piece_yaw(self, quat):
        """Direction of a piece on the table. ``axis_yaw``: taken from its long axis (local y), which stays horizontal
        when the piece lies on its edge; the usual yaw formula uses the local x axis, which then points up."""
        if not self.axis_yaw:
            return cut._yaw_from_quat_wxyz(quat)
        w, x, y, z = quat.unbind(dim=-1)
        return torch.atan2(2.0 * (w * z - x * y), 1.0 - 2.0 * (x * x + z * z))

    def _grasp_yaw(self, env, obj_quat):
        yaw = self._piece_yaw(obj_quat)
        base = torch.remainder(yaw + torch.pi / 2, torch.pi) - torch.pi / 2
        return base + cut._GRASP_YAW_OFFSET

    def _grasp_anchor(self, env, robot, obj_pos):
        yaw = self._piece_yaw(self._gather(env, "root_quat_w"))
        along, across, free = self._grasp_point(env, self._obj.clamp(max=len(self.OBJECTS) - 1))
        if self.free_first:
            self._grasp_free = free
        out = obj_pos.clone()
        out[:, 0] += across * torch.cos(yaw) - along * torch.sin(yaw)
        out[:, 1] += across * torch.sin(yaw) + along * torch.cos(yaw)
        return out

    def _in_goal(self, env, piece: int) -> torch.Tensor:
        """Per env: piece number ``piece`` lies where the other one will be put (which keeps its direction)."""
        other = self.OBJECTS[1 - piece]
        data = [env.scene[o].data for o in self.OBJECTS]
        yaw = [self._piece_yaw(d.root_quat_w) for d in data]
        s = torch.linspace(*self.EXTENT[self.OBJECTS[piece]], 21, device=env.device)  # points along the piece
        pts = data[piece].root_pos_w[:, None, :2] + s[None, :, None] * torch.stack([-torch.sin(yaw[piece]), torch.cos(yaw[piece])], dim=-1)[:, None]
        goal = env.scene[cut._PLATE_NAME].data.root_pos_w[:, :2].clone()
        goal[:, 0] += self.PLACE_X_SIGNS[1 - piece] * self.place_offset
        rel, y = pts - goal[:, None], yaw[1 - piece][:, None]
        along, across = -rel[..., 0] * torch.sin(y) + rel[..., 1] * torch.cos(y), rel[..., 0] * torch.cos(y) + rel[..., 1] * torch.sin(y)
        lo, hi = self.EXTENT[other]
        return ((across.abs() < sum(self.HALF_WIDTH.values()) + 0.005) & (along > lo - 0.01) & (along < hi + 0.01)).any(dim=1)

    def _pull_scale(self, env):
        return self._per_obj([self.fork_pull if o == cut._FORK_NAME else 1.0 for o in self.OBJECTS], env)

    def _first_object(self, env):
        """The knife, unless the fork lies on the knife (lifting the knife would drag the fork along) or where the knife
        will be put, or the fork blocks every grasp of the knife while the fork itself can be grasped."""
        if not self.free_first:
            return None
        n = env.num_envs
        free = [self._grasp_point(env, torch.full((n,), k, dtype=torch.long, device=env.device))[2] for k in (0, 1)]
        first = ~free[0] & free[1]
        if self.clear_goal_first:
            first = first | (self._in_goal(env, 1) & ~self._in_goal(env, 0))
        if self.top_first_dz > 0:
            z = torch.stack([env.scene[o].data.root_pos_w[:, 2] - self._table_z(env) for o in self.OBJECTS])
            raised = z - torch.tensor([self.FLAT_Z[o] for o in self.OBJECTS], device=env.device).unsqueeze(1)
            first = torch.where(raised[1] > self.top_first_dz, torch.ones_like(first), first)
            first = torch.where(raised[0] > self.top_first_dz, torch.zeros_like(first), first)
        return first.long()

    def _approach_target(self, env, anchor):
        out = anchor.clone()
        out[:, 2] = self._table_z(env) + self.hand_z_table
        return out

    def _close_target(self, env, anchor):
        return self._approach_target(env, anchor)

    def _preferred_along(self, env, cur, pos, yaw, lo, hi) -> torch.Tensor:
        """Where to hold piece ``cur[i]`` if nothing is in the way: position on the piece (its local y)."""
        return torch.tensor([self.GRASP_ALONG[o] for o in self.OBJECTS], device=env.device)[cur]

    def _grasp_point(self, env, cur: torch.Tensor):
        """Where to grasp piece ``cur[i]`` in env i: (along, across, free). ``along`` is the position on the piece
        (its local y), ``across`` the sideways offset of the hand. The grasp closest to the default one is taken
        for which the other piece is neither between nor under the open fingers; if there is none, the default
        grasp with free = False. A sideways offset puts the piece next to one finger instead of in the middle of
        the 8 cm opening, so that the other finger does not land on a piece lying alongside."""
        dev, n = env.device, env.num_envs
        idx = torch.arange(n, device=dev)
        pos = torch.stack([env.scene[o].data.root_pos_w for o in self.OBJECTS])  # (2, n, 3)
        yaws = torch.stack([self._piece_yaw(env.scene[o].data.root_quat_w) for o in self.OBJECTS])
        other = 1 - cur  # two pieces
        lo = torch.tensor([self.EXTENT[o][0] for o in self.OBJECTS], device=dev)
        hi = torch.tensor([self.EXTENT[o][1] for o in self.OBJECTS], device=dev)
        half_w = torch.tensor([self.HALF_WIDTH[o] for o in self.OBJECTS], device=dev)
        yaw, y_o = yaws[cur, idx], yaws[other, idx]
        default = self._preferred_along(env, cur, pos[cur, idx], yaw, lo[cur] + self.END_MARGIN, hi[cur] - self.END_MARGIN)
        # the other piece's centre line, sampled every 5 mm, in the current piece's frame (along, across)
        t = torch.linspace(0.0, 1.0, 41, device=dev)
        s_other = lo[other].unsqueeze(1) * (1 - t) + hi[other].unsqueeze(1) * t  # (n, 41) along the other's local y
        px = pos[other, idx, 0].unsqueeze(1) - s_other * torch.sin(y_o).unsqueeze(1) - pos[cur, idx, 0].unsqueeze(1)
        py = pos[other, idx, 1].unsqueeze(1) + s_other * torch.cos(y_o).unsqueeze(1) - pos[cur, idx, 1].unsqueeze(1)
        c, sn = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
        along_o = -sn * px + c * py  # local y of the current piece
        across_o = c * px + sn * py  # local x
        # candidates: every 5 mm along the piece (the default first), and sideways offsets that keep it between the fingers
        g = torch.cat([default.unsqueeze(1), torch.linspace(-0.15, 0.13, 57, device=dev).expand(n, -1)], dim=1)  # (n, 58)
        off = torch.tensor(self.ACROSS_OFFSETS, device=dev)  # (m,)
        valid = (g >= (lo[cur] + self.END_MARGIN).unsqueeze(1)) & (g <= (hi[cur] - self.END_MARGIN).unsqueeze(1))
        gap = self.FINGER_ALONG + 0.005  # half pad plus half a sample
        reach = (self.FINGER_ACROSS + half_w[other]).view(n, 1, 1)
        beside = (g.unsqueeze(2) - along_o.unsqueeze(1)).abs() < gap  # (n, 58, 41)
        near = (across_o.unsqueeze(1) - off.view(1, -1, 1)).abs() < reach  # (n, m, 41)
        blocked = torch.einsum("ngs,nms->ngm", beside.float(), near.float()) > 0  # (n, 58, m)
        free = valid.unsqueeze(2) & ~blocked
        cost = (g - default.unsqueeze(1)).abs().unsqueeze(2) + self.ACROSS_COST * off.abs().view(1, 1, -1)
        best = (cost + torch.where(free, 0.0, 1e3)).flatten(1).argmin(dim=1)
        ok = free.flatten(1).any(dim=1)
        along = torch.where(ok, g[idx, best // len(off)], default)
        across = torch.where(ok, off[best % len(off)], torch.zeros_like(default))
        return along, across, ok

    def _held(self, env) -> torch.Tensor:
        hand = self._ee_pos_w(env.scene["robot"])
        table = self._table_z(env)
        out = []
        for name in self.OBJECTS:
            p = env.scene[name].data.root_pos_w
            near = torch.linalg.norm(p[:, :2] - hand[:, :2], dim=1) < 0.17  # the pieces are 15 cm long from the root
            out.append((p[:, 2] > table + 0.03) & near)
        return torch.stack(out, dim=1)

    MAX_PLATE_SHIFT = 0.03  # m; the evaluation measures from the plate, but a demonstration that pushed it away is not kept

    def success_mask(self, env) -> torch.Tensor:
        plate = env.scene[cut._PLATE_NAME].data
        nominal = plate.default_root_state[:, :2] + env.scene.env_origins[:, :2]
        still = torch.linalg.norm(plate.root_pos_w[:, :2] - nominal, dim=1) < self.MAX_PLATE_SHIFT
        return super().success_mask(env) & still

    def _object_goals(self, env):
        plate = env.scene[cut._PLATE_NAME].data.root_pos_w
        base = env.scene["robot"].data.root_pos_w
        ok, reach = [], []
        for name, sign in zip(self.OBJECTS, self.PLACE_X_SIGNS):
            p = env.scene[name].data.root_pos_w
            target = plate[:, :2].clone()
            target[:, 0] += sign * 0.12
            ok.append(torch.all(torch.abs(p[:, :2] - target) <= self.GOAL_HALF, dim=1))
            on_table = p[:, 2] > plate[:, 2] - 0.05
            reach.append(on_table & (torch.linalg.norm(p[:, :2] - base[:, :2], dim=1) < self.REACH_M))
        return torch.stack(ok, dim=1), torch.stack(reach, dim=1)


class CutleryArrangementStateMachineV5(CutleryArrangementStateMachineV4):
    """v4 with a damped approach, so that the first grasp holds.

    v4 reached its success rate through its retries: 65% of its first grasps on the evaluation distribution missed
    the knife, and about half of its demonstrations contained a missed grasp for the policy to imitate.
    - The hand brakes before the table, settles 0.8 mm above the height at which the finger tips touch it, and only
      then closes. v4 arrived at 0.31 m/s, bounced and closed above the knife.
    - A piece with the other one alongside is held off-centre between the fingers when that keeps the far finger
      off the other piece; if the fork blocks every grasp of the knife, the fork is moved first.
    - The pieces are longer than their start areas are apart, so the fork often comes to rest on the knife. Lifting
      the knife then drags the fork along (14 of 163 such episodes failed, 8 of the other 349); the piece on top goes
      first, decided 12 steps into the episode when both lie still.
    - A fork that lies where the knife will be put goes first as well; otherwise the knife is put on it and moves again
      when the fork is picked up.
    - The fork is lifted straight up: pulled toward the robot, the end of its handle pushed the plate.
    - Heights are measured from the table, not from the plate, which a fork can raise; the direction of a piece comes
      from its long axis, so a piece on its edge can be picked up again.
    """

    vel_damping = 0.3
    settle_steps = 3
    approach_tol = 0.001
    hand_z_table = 0.113
    ACROSS_OFFSETS = (0.0, 0.0125, -0.0125, 0.025, -0.025)
    free_first = True
    top_first_dz = 0.002
    choose_after = 12
    axis_yaw = True
    table_z = 0.7089  # height of the resting plate's root, measured in the simulation
    fork_pull = 0.0
    clear_goal_first = True


class CutleryArrangementStateMachineV6(CutleryArrangementStateMachineV5):
    """v5 with a descent that a policy can imitate.

    v5 grasps at the first attempt, but the policy trained on it stopped 5-10 mm too high, closed on nothing and did not
    recover: its brake depends on the velocity, which the policy does not see. Here the commanded height is below the
    hand all the way down, to a piece and to the goal, and the table stops it; pieces are lifted and carried at a steady
    speed.

    The second lesson concerns decisions. v5 takes the fork first in half of the episodes, depending on 2 mm of height, and
    holds a piece at the nearest free spot, however narrow. The policy blended the cases: it came down 4 cm beside the fork
    and stopped with a finger on it. Here the fork is always first. That is also the order without conflicts: the fork can
    lie on the knife (134 of 400 starts) or where the knife will be put, the knife never does either to the fork. And the
    place where the fork is held follows one continuous rule (_preferred_along).
    """

    guard_lead = 0.004
    guard_slope = 0.2
    guard_lower = True
    hover_speed = 0.0025
    carry_speed = 0.0025
    carry_tol = 0.012
    hover_over_grasp = True

    OBJECTS = (cut._FORK_NAME, cut._KNIFE_NAME)
    PLACE_X_SIGNS = (-1.0, +1.0)
    free_first = False
    top_first_dz = 0.0
    clear_goal_first = False
    choose_after = 0
    yaw_jitter = 0.3
    knife_gap: float = 0.030  # m between the middle of the fingers on the fork and the knife's near end
    fork_far: float = -0.10  # m on the fork: held farther out on the handle it slips
    ACROSS_COST = 6.0  # moving along the piece is preferred to holding it off-centre

    def _preferred_along(self, env, cur, pos, yaw, lo, hi):
        """The knife as in v4. The fork as in v4 too, but always nearer to the robot than the knife's near end by
        ``knife_gap``, whether or not the knife is within reach of the fingers: one rule without cases."""
        along = super()._preferred_along(env, cur, pos, yaw, lo, hi)
        knife = env.scene[cut._KNIFE_NAME].data
        ends = knife.root_pos_w[:, 1:2] + torch.cos(self._piece_yaw(knife.root_quat_w)).unsqueeze(1) * torch.tensor(self.EXTENT[cut._KNIFE_NAME], device=env.device)
        near = ends.min(dim=1).values
        c = torch.cos(yaw)
        waiting = near > env.scene[cut._PLATE_NAME].data.root_pos_w[:, 1] + 0.10  # the knife still lies where it started
        limit = (near - self.knife_gap - pos[:, 1]) / torch.where(c < 0.5, torch.ones_like(c), c)
        return torch.where((cur == self.OBJECTS.index(cut._FORK_NAME)) & waiting & (c >= 0.5), torch.minimum(along, limit).clamp_min(self.fork_far), along)


# ------------------------------------------------------------------------------------------------
class ToyBlocksCollectionStateMachineV2(_GatedPickPlace, toy.ToyBlocksCollectionStateMachine):
    m = toy
    OBJECTS = toy._OBJECT_NAMES
    PHASES = {
        HOVER: (150, 400, 0.010),
        APPROACH: (20, 300, 0.004),
        CLOSE: (30, 30, None),
        LIFT: (30, 250, 0.015),
        CARRY: (40, 400, 0.006),
        LOWER: (15, 250, 0.006),
        RELEASE: (30, 30, None),
        RETREAT: (30, 30, None),
    }
    MAX_ROUND_STEPS = 3500  # 58.3 s, below the 60 s evaluation episode
    # Box frame ranges of the evaluation term (eval/toy_blocks_collection_eval.py)
    BOX_X, BOX_Y, BOX_Z = (-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)

    def _grasp_yaw(self, env, obj_quat):
        base = toy._yaw_from_quat_wxyz(obj_quat)
        return base + self._per_obj([toy._GRASP_YAW_OFFSET_PER_OBJECT.get(o, 0.0) for o in self.OBJECTS], env)

    def _grasp_anchor(self, env, robot, obj_pos):
        retreat = self._per_obj([toy._GRASP_RETREAT_PER_OBJECT.get(o, 0.0) for o in self.OBJECTS], env)
        out = obj_pos.clone()
        delta = out[:, :2] - robot.data.root_pos_w[:, :2]
        out[:, :2] -= retreat.unsqueeze(1) * delta / torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
        out[:, :2] += self._per_obj([toy._GRASP_XY_OFFSET_PER_OBJECT.get(o, (0.0, 0.0)) for o in self.OBJECTS], env)
        return out

    def _close_target(self, env, anchor):
        z = self._per_obj([toy._GRASP_Z_AT_CLOSE_PER_OBJECT.get(o, 0.0) for o in self.OBJECTS], env)
        out = anchor.clone()
        out[:, 2] += z
        return out

    def _place_point(self, env):
        place = env.scene[toy._STORAGE_BOX_NAME].data.root_pos_w.clone()
        place[:, :2] += self._per_obj([toy._DROP_XY_OFFSET_PER_OBJECT.get(o, (0.0, 0.0)) for o in self.OBJECTS], env)
        return place

    def _release_hand_z(self, env):
        return toy._RELEASE_Z_OFFSET  # v1 drops the blocks from 15 cm above the box root

    def _in_box(self, env) -> torch.Tensor:
        """(num_envs, objects): block root inside the box ranges of the evaluation term."""
        box = env.scene[toy._STORAGE_BOX_NAME]
        inside = []
        for name in self.OBJECTS:
            off = quat_apply_inverse(box.data.root_quat_w, env.scene[name].data.root_pos_w - box.data.root_pos_w)
            ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            for axis, (lo, hi) in enumerate((self.BOX_X, self.BOX_Y, self.BOX_Z)):
                ok &= (off[:, axis] > lo) & (off[:, axis] < hi)
            inside.append(ok)
        return torch.stack(inside, dim=1)

    def _object_goals(self, env):
        floor = env.scene[toy._STORAGE_BOX_NAME].data.root_pos_w[:, 2] - 0.10  # below the table: fallen
        reach = torch.stack([env.scene[name].data.root_pos_w[:, 2] > floor for name in self.OBJECTS], dim=1)
        return self._in_box(env), reach

    def _held(self, env) -> torch.Tensor:
        hand = self._ee_pos_w(env.scene["robot"])
        rest = torch.stack([env.scene[o].data.root_pos_w[:, 2] for o in self.OBJECTS]).min(dim=0).values  # lowest block
        out = []
        for name in self.OBJECTS:
            p = env.scene[name].data.root_pos_w
            out.append((p[:, 2] > rest + 0.04) & (torch.linalg.norm(p[:, :2] - hand[:, :2], dim=1) < 0.05))
        return torch.stack(out, dim=1) & ~self._in_box(env)

    def success_mask(self, env) -> torch.Tensor:
        return self._in_box(env).all(dim=1)


class ToyBlocksCollectionStateMachineV4(ToyBlocksCollectionStateMachineV2):
    """v2 with recovery: a missed grasp is retried at once, a block outside the box is picked again."""

    max_retries = 2


class ToyBlocksCollectionStateMachineV5(ToyBlocksCollectionStateMachineV4):
    """v4 with a damped, settled grasp around the middle of each block.

    v1-v4 send the hand to 2 cm above a block's root, about 7 cm lower than the table allows, so the arm runs into the
    table (or the palm onto the 6.4 cm high bridge) and the gripper closes when the hand happens to stand still. Their
    grasp points are offsets in world axes from a root that is not the block's middle (the cylinder's root is at one
    end), which are wrong as soon as a block has turned.
    - The grasp point is the block's middle and the gripper closes on two parallel faces, both fixed in the block's
      own frame, so they stay right for a turned block and in a retry.
    - The hand stops above the table (fingertips 1 mm above it; 21 mm for the 6.4 cm high bridge, whose top the palm
      would touch otherwise), brakes and settles before the gripper closes, as in the cutlery machine v5.
    - The block is lifted and carried 28 cm above the box's floor instead of 40 cm: high enough for the box's 11 cm walls.
    - It is released from above the walls. v1-v4 lower the hand to 15 cm above the box's floor, where the palm rests on a
      wall if the block is placed off the middle; pushed against it, the hand slid up to 27 cm sideways.
    """

    PHASES = ToyBlocksCollectionStateMachineV2.PHASES | {CARRY: (40, 400, 0.012), LOWER: (15, 250, 0.008)}

    vel_damping = 0.3
    settle_steps = 3
    approach_tol = 0.0015
    hover_over_grasp = True
    yaw_follow = 40
    lift_z = 0.17
    carry_z = 0.28
    disturb_low = 0.060  # the fingertips are level with the top of the bridge 5 cm above the grasp height
    disturb_high = 0.100
    table_z: float = 0.3639  # top of the table
    # from the USD meshes, in the block's own frame: its middle (m) and the directions in which it can be grasped
    MIDDLE = {"green_block": (0.0155, 0.0060, 0.0), "blue_block": (0.0, 0.0360, -0.0030), "red_block": (-0.0156, 0.0001, 0.0)}
    CLOSE_ALONG = {"green_block": ((-0.309, 0.951, 0.0), (0.951, 0.309, 0.0)),  # square footprint, turned by 18 degrees
                   "blue_block": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # across the cylinder, however it has rolled
                   "red_block": ((0.0, 0.0, 1.0),)}  # across the prism's thickness
    # The palm ends 6.6 cm below the hand's origin, the fingertips 11.2 cm below it.
    HAND_Z = {"green_block": 0.133, "blue_block": 0.113, "red_block": 0.113}  # hand above the table while closing
    release_hand_z = 0.185  # hand above the box's floor when it lets go: the palm 1 cm above the walls

    def _grasp_yaw(self, env, obj_quat):
        n = env.num_envs
        idx = self._obj.clamp(max=len(self.OBJECTS) - 1)
        k = max(len(v) for v in self.CLOSE_ALONG.values())
        table = torch.tensor([[(self.CLOSE_ALONG[o] * k)[j] for j in range(k)] for o in self.OBJECTS], device=env.device)  # (objects, k, 3)
        axes = quat_apply(obj_quat.repeat_interleave(k, dim=0), table[idx].reshape(-1, 3)).view(n, k, 3)
        level = axes[..., 2].abs()  # the most horizontal direction (the first one if several are)
        best = (level > level.min(dim=1, keepdim=True).values + 0.05).long().argmin(dim=1)
        a = axes[torch.arange(n, device=env.device), best]
        # the fingers move along the hand's y axis, which points to yaw - 90 degrees; yaw modulo pi, around 135 degrees
        # (joint 7 in the middle of its range)
        yaw = torch.atan2(a[:, 1], a[:, 0]) + torch.pi / 2
        return torch.remainder(yaw - torch.pi / 4, torch.pi) + torch.pi / 4

    def _grasp_anchor(self, env, robot, obj_pos):
        middle = quat_apply(self._gather(env, "root_quat_w"), self._per_obj([self.MIDDLE[o] for o in self.OBJECTS], env))
        out = obj_pos.clone()
        out[:, :2] += middle[:, :2]
        return out

    def _approach_target(self, env, anchor):
        out = anchor.clone()
        out[:, 2] = env.scene.env_origins[:, 2] + self.table_z + self._per_obj([self.HAND_Z[o] for o in self.OBJECTS], env)
        return out

    def _close_target(self, env, anchor):
        return self._approach_target(env, anchor)

    def _release_hand_z(self, env):
        return self.release_hand_z


class ToyBlocksCollectionStateMachineV6(ToyBlocksCollectionStateMachineV5):
    """v5 with a descent that a policy can imitate, as in the cutlery machine v6. The early closings (slip_prob) happen
    above the blocks: the bridge is 6.4 cm high and held 2.1 cm above the table, the other two are 3.6 cm high."""

    guard_lead = 0.004
    guard_slope = 0.2
    guard_lower = True
    hover_speed = 0.0025
    carry_speed = 0.0025
    yaw_jitter = 0.3
    slip_low = 0.050
    slip_high = 0.080
