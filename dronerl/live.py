"""One drone flown by a person: the training environment's rules for a single env, arming, restarts and recording.
No window and no radio here (scripts/fly.py adds those), so tests drive it with scripted stick input.

Phases, as on a Betaflight quad:
    READY   at the start point, frozen. Arm with the throttle down (arming with throttle up is refused).
    ARMED   still frozen; the flight starts when the throttle stick passes the hover command, so the quad does not drop
            from its start height while the pilot gets ready. The start is level, at rest, motors at hover.
    FLYING  every tick() is one 10 ms step of RaceEnv with the stick command, recorded.
    ENDED   success, crash, miss, timeout or disarm. Disarming (or the reset switch, or restart()) goes back to READY.
The start, the crash and gate rules, the success rule and the time limit are RaceEnv's. Randomisation level 0 (default) is the
nominal quad with no wind, noise or pushes; level r draws parameters, wind and pushes as a training reset at difficulty r does.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .course import Reason
from .courses import from_arrays
from .env import EnvCfg, RaceEnv
from .flights import Flight
from .mathutils import quat_from_euler
from .radio import Profile
from .track import TrackCfg

READY, ARMED, FLYING, ENDED = "ready", "armed", "flying", "ended"
ARM_THROTTLE = -0.9          # throttle stick must be below this (5 % travel) to arm


class LiveFlight:
    def __init__(self, course: dict, profile: Profile, randomize=0.0, seed=0, device="cpu", env_cfg=None, params=None, source="human",
                 info=None, keep_obs=False):
        """course: courses.to_arrays() dict. keep_obs: also keep the observation of every sample (tests)."""
        self.course, self.profile, self.randomize, self.source = course, profile, float(randomize), source
        self.info = dict(info or {})
        cfg = env_cfg or EnvCfg(push_prob=EnvCfg.push_prob if randomize > 0 else 0.0)
        self.env = RaceEnv(1, device, cfg, TrackCfg(layout=from_arrays([course]), marks=bool(course["marks"])), params, seed=seed,
                           auto_reset=False)
        self.env.fixed_difficulty = self.randomize
        p = self.env.sim.params
        self._rate_args = dict(max_rate=p.max_rate, w_min=p.w_min, w_max=p.w_max)
        self.keep_obs = keep_obs
        self.last_reset = False
        self.restart()

    # ---------------------------------------------------------------- control
    def restart(self):
        env, every = self.env, torch.ones(1, dtype=torch.bool, device=self.env.device)
        env.reset_mask(every)
        st = env.course.state
        quat = quat_from_euler(torch.zeros(1, device=env.device), torch.zeros(1, device=env.device), st.start_yaw)
        zero = torch.zeros(1, 3, device=env.device)
        env.sim.reset(every, st.start_pos, zero, quat, randomize=self.randomize)   # level and at rest, unlike a training start
        env.level = torch.full((1,), self.randomize, device=env.device)
        a0 = torch.zeros(1, 4, device=env.device)
        a0[:, 0] = env.sim.hover_action()
        env.hist = a0[:, None].expand(-1, env.hist.shape[1], -1).clone()
        self.hover = float(a0[0, 0])
        self.phase, self.message, self.outcome = READY, "arm to start", None
        self.log = {k: [] for k in ("sim_state", "hist", "next_gate", "steps", "since_last", "action", "raw", "wall", "obs")}
        self.t_start = None
        self.saved = False
        self.action = a0[0].cpu().numpy()

    def tick(self, raw, now=None):
        """One control period with raw radio axes (A,). Steps the simulator when FLYING. Returns the phase."""
        now = time.perf_counter() if now is None else now
        prof = self.profile
        armed = prof.armed(raw)
        reset = prof.reset_on(raw)
        if reset and not self.last_reset:
            self.last_reset = True
            if self.phase == FLYING:
                self._end("stopped")
            self.restart()
            return self.phase
        self.last_reset = reset
        sticks = prof.sticks(raw)
        action = prof.action(raw, **self._rate_args)
        self.action = action
        if self.phase == READY:
            if armed and sticks["throttle"] < ARM_THROTTLE:
                self.phase, self.message = ARMED, "armed: throttle up to take off"
            elif armed:
                self.message = "throttle down to arm"
            else:
                self.message = "arm to start"
        elif self.phase == ARMED:
            if not armed:
                self.phase, self.message = READY, "arm to start"
            elif action[0] >= self.hover:
                self.phase, self.message, self.t_start = FLYING, "", now
        elif self.phase == ENDED:
            if not armed:
                self.restart()
            return self.phase
        if self.phase != FLYING:
            return self.phase
        if not armed:
            self._end("disarmed")
            return self.phase
        self._step(action, raw, now)
        return self.phase

    def _step(self, action, raw, now):
        env, s, L = self.env, self.env.sim, self.log
        L["sim_state"].append(s.get_state()[0].cpu().numpy())
        L["hist"].append(env.hist[0].cpu().numpy())
        L["next_gate"].append(int(env.next_gate[0]))
        L["steps"].append(int(env.steps[0]))
        L["since_last"].append(int(env.since_g2[0]))
        L["action"].append(np.asarray(action, dtype=np.float32))
        L["raw"].append(np.asarray(raw, dtype=np.float32))
        L["wall"].append(now - self.t_start)
        if self.keep_obs:
            L["obs"].append(env.observe()[0][0].cpu())
        _, _, _, done, timeout, info = env.step(torch.as_tensor(action, device=env.device)[None])
        self.info_last = info
        if bool(done[0]):
            self._end("success" if bool(info["success"][0]) else "timeout" if bool(timeout[0]) else Reason(int(info["reason"][0])).name)

    def _end(self, outcome):
        self.phase, self.outcome = ENDED, outcome
        self.final_state = self.env.sim.get_state()[0].cpu().numpy()
        nice = outcome.lower().replace("_", " ")
        self.message = (f"SUCCESS {self.lap:.2f} s" if outcome == "success" else nice.upper()) + " - disarm to reset"

    # ---------------------------------------------------------------- readouts
    @property
    def gates(self):
        return int(self.env.next_gate[0])

    @property
    def n_gates(self):
        return int(self.env.goal[0])

    @property
    def flight_time(self):
        return len(self.log["action"]) * self.env.cfg.dt

    @property
    def lap(self):
        return float(self.env.lap[0]) if self.gates >= self.n_gates else math.nan

    def flight(self) -> Flight | None:
        """The current or last flight as a version 2 record, or None before take-off."""
        L = self.log
        if not L["action"]:
            return None
        st = np.stack(L["sim_state"])
        names = self.env.sim.state_layout()
        cols, off = {}, 0
        for k, w in names:
            cols[k] = st[:, off:off + w]
            off += w
        final = self.final_state if self.phase == ENDED else self.env.sim.get_state()[0].cpu().numpy()
        info = dict(self.info, course=self.course.get("name", ""), profile=self.profile.to_dict(), randomize=self.randomize)
        return Flight(pos=cols["pos"], quat=cols["quat"], vel=cols["vel"], omega=cols["omega"], action=np.stack(L["action"]),
                      course=self.course, sim_state=st, state_names=[(k, w) for k, w in names], sim_params=self.env.sim.get_params()[0].cpu().numpy(),
                      hist=np.stack(L["hist"]), next_gate=np.array(L["next_gate"]), steps=np.array(L["steps"]),
                      since_last=np.array(L["since_last"]), raw=np.stack(L["raw"]), wall=np.array(L["wall"]), final_state=final,
                      outcome=self.outcome or "stopped", gates=self.gates, lap=self.lap, source=self.source, level=self.randomize, info=info)


class PolicyPilot:
    """Scripted stick input from a trained policy, for tests and demos without a person: each read() returns the raw radio axes that
    the profile turns back into the policy's command for the current state. Before take-off it arms with the throttle down, then
    raises it. Policy flights must be saved with source="policy"."""

    def __init__(self, live: LiveFlight, policy, num_axes=8):
        from .radio import raw_for, thrust_to_stick
        self.live, self.policy, self.num_axes, self.name = live, policy, num_axes, "policy pilot"
        self._raw_for, self._thr = raw_for, thrust_to_stick
        self.k = 0

    @torch.no_grad()
    def read(self):
        lv, prof = self.live, self.live.profile
        self.k += 1
        if lv.phase == READY:
            return self._raw_for(prof, {"throttle": -1.0}, self.num_axes, arm=True)
        if lv.phase == ENDED:
            return self._raw_for(prof, {"throttle": -1.0}, self.num_axes, arm=False)
        if lv.phase == ARMED:
            act = torch.tensor([[lv.hover + 1e-3, 0.0, 0.0, 0.0]])
        else:
            act = self.policy(lv.env, lv.env.observe()[0]).clamp(-1, 1).cpu()
        a = act[0].double().numpy()
        r = lv._rate_args
        rates = prof.rates
        sticks = dict(throttle=float(self._thr(a[0], prof.throttle_curve, r["w_min"], r["w_max"])))
        for i, k in enumerate(("roll", "pitch", "yaw")):
            sticks[k] = float(rates.stick_for(k, math.degrees(a[i + 1] * r["max_rate"][i])))
        return self._raw_for(prof, sticks, self.num_axes, arm=True)

    def close(self):
        pass


def nearest(st, cam_pos, cam_fwd, gates=6, cyl=8, box=4):
    """The part of a one-course TrackState worth drawing from cam_pos (3,) looking along cam_fwd (3,): the nearest gates (those
    more than 3 m behind the camera last), cylinders and boxes. Returns (TrackState with that many slots, cylinder and box indices).
    Ray-casting cost grows with every object, and haze hides the far ones anyway."""
    from .track import TrackState
    n = int(st.n_gates[0])
    d = st.gate_pos[0, :n] - cam_pos
    dist = d.norm(dim=1)
    score = dist + 1000.0 * (((d @ cam_fwd) < 0) & (dist > 3.0)).float()
    g = score.topk(min(gates, n), largest=False).indices
    g = torch.cat((g, g[-1:].expand(gates - len(g)))) if len(g) < gates else g
    def pick(xy, on, k):
        far = torch.where(on[0], (xy[0, :, :2] - cam_pos[:2]).norm(dim=1), torch.full_like(on[0], 1e9, dtype=torch.float32))
        i = far.topk(min(k, len(far)), largest=False).indices
        return torch.cat((i, i[-1:].expand(k - len(i)))) if len(i) < k else i
    ci, bi = pick(st.cyl_xy, st.cyl_on, cyl), pick(st.box_pos, st.box_on, box)
    return TrackState(gate_pos=st.gate_pos[:, g], gate_yaw=st.gate_yaw[:, g], gate_last=st.gate_last[:, g], n_gates=st.n_gates,
                      cyl_xy=st.cyl_xy[:, ci], cyl_r=st.cyl_r[:, ci], cyl_h=st.cyl_h[:, ci], cyl_on=st.cyl_on[:, ci],
                      box_pos=st.box_pos[:, bi], box_half=st.box_half[:, bi], box_yaw=st.box_yaw[:, bi], box_on=st.box_on[:, bi],
                      start_pos=st.start_pos, start_yaw=st.start_yaw), ci, bi
