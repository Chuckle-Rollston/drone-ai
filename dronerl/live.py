"""One drone flown by a person: the training environment's rules for a single env, arming, restarts and recording.
No window and no radio here (scripts/fly.py adds those), so tests drive it with scripted stick input.

Phases, as on a Betaflight quad:
    READY   at the start point, frozen. Arm with the throttle down (arming with throttle up is refused).
    ARMED   still frozen; the flight starts when the throttle stick passes the hover command, so the quad does not drop
            from its start height while the pilot gets ready. The start is level, at rest, motors at hover.
    FLYING  every tick() is one 10 ms step of RaceEnv with the stick command, recorded.
    ENDED   success, crash, miss, timeout, disarm or restart. Frozen until the pilot chooses: keep, discard (roll stick right / left,
            held 0.4 s, or keys/switches through decide()) or rewind (pitch stick back). Disarming takes the default: successes are
            kept, everything else discarded. `pending` then says which; the caller saves (or not) and calls restart().
    REWOUND after a rewind: the exact recorded state of a sample `rewind_s` back, later samples dropped, frozen for a countdown,
            then FLYING again. The saved flight is therefore one continuous trajectory; info["rewinds"] counts the rewinds.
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

READY, ARMED, FLYING, ENDED, REWOUND = "ready", "armed", "flying", "ended", "rewound"
ARM_THROTTLE = -0.9          # throttle stick must be below this (5 % travel) to arm


class Pacer:
    """Locks simulation steps to the wall clock. due(now) says how many dt steps to run now: all that are due, so the simulation
    keeps real time however long a frame took; more than max_behind steps behind (a stall) the backlog is dropped, not run fast.
    (Ported from the radio branch, worktree-agent-a5e3a593097417757 2328207: one step per loop pass ran the simulation at 0.6x
    whenever a 60 Hz present took longer than 10 ms, then sped back up, which the owner felt as "everything speeds up".)"""

    def __init__(self, dt, now, max_behind=10):
        self.dt, self.next, self.max_behind, self.dropped = dt, now, max_behind, 0

    def hold(self, now):
        """Paused or busy on purpose: no steps are owed for the time until now."""
        self.next = now

    def due(self, now, speed=1.0):
        step = self.dt / speed
        if now - self.next > self.max_behind * step:
            self.next, self.dropped = now, self.dropped + 1
        if now < self.next:
            return 0
        n = min(int((now - self.next) / step) + 1, self.max_behind)
        self.next += n * step
        return n


class LiveFlight:
    def __init__(self, course: dict, profile: Profile, randomize=0.0, seed=0, device="cpu", env_cfg=None, params=None, source="human",
                 info=None, keep_obs=False, rewind_s=2.0, countdown_s=1.0):
        """course: courses.to_arrays() dict. keep_obs: also keep the observation of every sample (tests).
        rewind_s: how far a rewind goes back; countdown_s: frozen time after a rewind before the flight continues."""
        self.course, self.profile, self.randomize, self.source = course, profile, float(randomize), source
        self.info = dict(info or {})
        cfg = env_cfg or EnvCfg(push_prob=EnvCfg.push_prob if randomize > 0 else 0.0)
        self.env = RaceEnv(1, device, cfg, TrackCfg(layout=from_arrays([course]), marks=bool(course["marks"])), params, seed=seed,
                           auto_reset=False)
        self.env.fixed_difficulty = self.randomize
        p = self.env.sim.params
        self._rate_args = dict(max_rate=p.max_rate, w_min=p.w_min, w_max=p.w_max)
        self.keep_obs = keep_obs
        self.rewind_s, self.countdown = float(rewind_s), int(round(countdown_s / self.env.cfg.dt))
        self._edges = {}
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
        self.pending = None           # "keep" or "discard" once the pilot (or the default) has decided about an ended flight
        self.rewinds = []             # (sample rewound to, samples before the rewind)
        self.wait = 0                 # ticks left before a rewound flight continues
        self._gesture, self._g_ticks, self._g_ready = None, 0, False
        self.action = a0[0].cpu().numpy()

    def default_choice(self):
        """What happens to an ended flight nobody decided about: successes are kept, everything else is discarded."""
        return "keep" if self.outcome == "success" else "discard"

    def decide(self, choice):
        """keep | discard | rewind | restart, from a key or switch. keep/discard only apply to an ended flight; restart ends a flight
        in progress (it is then discarded unless it was a success) and pending tells the caller to deal with it."""
        if choice == "rewind":
            self.rewind()
        elif choice in ("keep", "discard") and self.phase == ENDED:
            self.pending = choice
        elif choice == "restart":
            if self.phase in (FLYING, REWOUND):
                self._end("stopped")
            if self.phase == ENDED:
                self.pending = self.pending or self.default_choice()
            else:
                self.restart()

    def rewind(self, seconds=None):
        """Go back `seconds` (default rewind_s) of recorded flight: the simulator and env counters get the exact recorded state of that
        sample, later samples are dropped, and the flight continues after a countdown. So the record stays one continuous flight."""
        L = self.log
        if self.phase not in (FLYING, ENDED, REWOUND) or not L["action"]:
            return False
        n = len(L["action"])
        k = max(0, n - int(round((self.rewind_s if seconds is None else seconds) / self.env.cfg.dt)))
        env, dev = self.env, self.env.device
        one = torch.ones(1, dtype=torch.bool, device=dev)
        env.sim.set_state(one, torch.as_tensor(L["sim_state"][k], device=dev)[None])
        env.hist = torch.as_tensor(L["hist"][k], device=dev)[None].clone()
        env.next_gate = torch.tensor([L["next_gate"][k]], device=dev)
        env.steps = torch.tensor([L["steps"][k]], device=dev)
        env.since_g2 = torch.tensor([L["since_last"][k]], device=dev)
        if L["next_gate"][k] < self.n_gates:
            env.lap = torch.zeros(1, device=dev)
        for key in L:
            del L[key][k:]
        sp = [float(np.linalg.norm(s[3:6])) for s in L["sim_state"]]
        env.top_speed = torch.tensor([max(sp, default=0.0)], device=dev)
        self.rewinds.append((k, n))
        self.phase, self.outcome, self.pending, self.saved = REWOUND, None, None, False
        self.wait = self.countdown
        return True

    def _switch_edge(self, name, raw):
        sw = getattr(self.profile, name, None)
        on = bool(sw(raw)) if sw is not None else False
        rise = on and not self._edges.get(name, True)       # True at first: a switch already on does not fire
        self._edges[name] = on
        return rise

    def tick(self, raw, now=None):
        """One control period with raw radio axes (A,). Steps the simulator when FLYING. Returns the phase."""
        now = time.perf_counter() if now is None else now
        prof = self.profile
        armed = prof.armed(raw)
        if self._switch_edge("reset", raw):
            self.decide("restart")
            return self.phase
        if self._switch_edge("rewind", raw):
            self.rewind()
        for name in ("keep", "discard"):
            if self._switch_edge(name, raw):
                self.decide(name)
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
                self.pending = self.pending or self.default_choice()
            else:
                self._gestures(sticks)
            return self.phase
        elif self.phase == REWOUND:
            if not armed:
                self._end("disarmed")
                return self.phase
            self.wait -= 1
            if self.wait > 0:
                return self.phase
            self.phase = FLYING
        if self.phase != FLYING:
            return self.phase
        if not armed:
            self._end("disarmed")
            return self.phase
        self._step(action, raw, now)
        return self.phase

    GESTURE_TICKS = 40           # 0.4 s held

    def _gestures(self, s):
        """After a flight: roll stick right = keep, left = discard, pitch stick back = rewind, each held 0.4 s. The sticks must first
        come back near centre, so a crash with full deflection decides nothing."""
        if not self._g_ready:
            self._g_ready = abs(s["roll"]) < 0.3 and s["pitch"] > -0.3
            return
        g = "keep" if s["roll"] > 0.8 else "discard" if s["roll"] < -0.8 else "rewind" if s["pitch"] < -0.8 else None
        self._g_ticks = self._g_ticks + 1 if g == self._gesture else 1
        self._gesture = g
        if g and self._g_ticks >= self.GESTURE_TICKS:
            self._gesture, self._g_ready = None, False
            self.decide(g)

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
        self.phase, self.outcome, self.pending = ENDED, outcome, None
        self._gesture, self._g_ticks, self._g_ready = None, 0, False
        self.final_state = self.env.sim.get_state()[0].cpu().numpy()
        self.message = "\n".join(self.status_lines())

    def status_lines(self):
        """Text for the middle of the screen: outcome and choices after a flight, countdown after a rewind, the finish rule after the
        last gate. Empty while there is nothing to say."""
        if self.phase == ENDED:
            o = self.outcome
            title = f"SUCCESS  {self.lap:.2f} s" if o == "success" else o.lower().replace("_", " ").upper()
            return [title, f"{self.gates}/{self.n_gates} gates   {self.flight_time:.2f} s",
                    "",
                    f"KEEP     roll stick RIGHT (hold)   or Enter",
                    f"DISCARD  roll stick LEFT (hold)    or Backspace",
                    f"REWIND   pitch stick BACK (hold)   or Z   ({self.rewind_s:g} s back)",
                    f"disarm or R: {self.default_choice()} and restart"]
        if self.phase == REWOUND:
            return [f"REWOUND {self.rewind_s:g} s", f"go in {self.wait * self.env.cfg.dt:.1f} s"]
        if self.phase == FLYING and self.gates >= self.n_gates:
            c, s = self.env.cfg, self.env.sim
            v, z, t = float(s.vel[0].norm()), float(s.pos[0, 2]), int(self.env.since_g2[0]) * c.dt
            need = c.finish_steps * c.dt
            bar = "#" * int(10 * min(t / need, 1.0) + 1e-6)
            return ["LAST GATE - BRAKE",
                    f"speed {v:4.1f} m/s  (finish below {c.finish_speed:g})" + ("  ok" if v < c.finish_speed else ""),
                    f"height {z:3.1f} m  (stay above {c.finish_alt:g})" + ("  ok" if z > c.finish_alt else ""),
                    f"[{bar:<10s}] {min(t, need):.2f} of {need:.2f} s since the gate"]
        return []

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
        info = dict(self.info, course=self.course.get("name", ""), profile=self.profile.to_dict(), randomize=self.randomize,
                    rewinds=len(self.rewinds), rewound=[[int(k), int(n)] for k, n in self.rewinds])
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
                      start_pos=st.start_pos, start_yaw=st.start_yaw,
                      gate_pitch=st.gate_pitch[:, g], gate_roll=st.gate_roll[:, g]), ci, bi   # tilted / flat (dive) gates keep their pose
