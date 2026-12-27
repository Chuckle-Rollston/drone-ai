"""Vectorised gate racing environment (state-based observations, auto-reset). The course is the two-gate one, or a long
track when course_cfg is a TrackCfg; both give observations of the same size and meaning."""
import dataclasses
import math
from dataclasses import dataclass

import torch

from .course import Course, CourseCfg, gate_axes, to_gate
from .mathutils import quat_from_euler, quat_to_mat
from .physics import QuadParams, QuadSim
from .track import MovingTrackState, Track, TrackCfg, as_moving


@dataclass
class EnvCfg:
    dt: float = 0.01
    max_steps: int = 1000          # 10 s
    steps_per_gate: int = 250      # long tracks: the limit is this per gate plus 5 s
    bank_size: int = 16384         # long tracks: layouts held ready for training resets
    bank_steps: int = 2400         # ... and renewed after this many steps
    # Success = both gates, then a controlled recovery: at least finish_steps after gate 2, slow and clear of the ground.
    # (Ending 0.5 s after gate 2 regardless of state taught the policy to dive through and crash just afterwards.)
    finish_steps: int = 50
    finish_speed: float = 3.0
    finish_alt: float = 0.5
    virtual_dist: float = 6.0      # target point beyond gate 2
    # reward
    k_progress: float = 1.0        # per metre closed on the target
    r_gate: float = 10.0
    r_finish: float = 10.0
    k_brake: float = 0.3           # after gate 2 only: reward per m/s of speed shed (potential-based)
    r_time: float = 0.01           # per step, max total 10
    r_crash: float = 20.0          # also used for a miss; exceeds every running cost of a full-length noisy episode
    crash_ramp: float = 0.3        # curriculum difficulty at which r_crash reaches full size (a quarter of it at 0);
                                   # a full penalty from the start taught the policy to hover in front of gate 1
    k_smooth: float = 0.015        # * |a_t - a_{t-1}|^2
    k_rate: float = 0.0002         # * |omega|^2
    k_view: float = 0.01           # penalty when the target leaves the camera axis (needed by the vision student)
    loop_shape: bool = False       # power loops: on a loop leg the progress target is first the loop's top (above the gate, by the
                                   # room under the ceiling, 1.5-3 m radius), then, once the drone is up there, the gate again
    pl3_shape: bool = False        # three-gate power loops: on the legs to x+1 and x+2 the progress target is first a point on the
                                   # gate's approach side (half the x -> x+1 height before it, at its height), then the gate
    dive_shape: bool = False       # dives: on the legs to the flat gates and to the exit gate the progress target is first a point
    dive_wp: float = 0.6           # this far before the gate on its approach side (along minus its pass direction; at most half the
                                   # leg), until the drone comes within 0.4 m of it, then the gate. Telescoping
    hg_wp: float = 0.0             # horizontal gates (track.hgates; needs dive_shape): the progress target is first the point hg_wp m
                                   # before the opening on its pass axis (under a climbing gate, over a diving one), until the drone is
                                   # within hg_wp_tol of it, then the gate: a steep final approach (25 Dec 2026: el2a passed 13 % of
                                   # them at a 11-18 deg climb and ~17 m/s against a feasible 6.7-8.5 m/s). 0: dive_wp as before
    hg_wp_tol: float = 0.4
    hg_wp_angle: float = 90.0      # deg: the approach waypoint lies hg_wp back along a line through the opening's centre at this angle
                                   # above the horizontal approach direction (90: straight under/over it on the pass axis, as before;
                                   # e.g. 35: a straight slanted climb through the opening, which the pass rule accepts)
    k_hg_align: float = 0.0        # reward on passing a horizontal gate: k * max(0, cos(angle between the velocity and the pass
                                   # direction)), 1 for a vertical pass. 0 = off (bit-identical)
    hg_flat_fast: bool = False     # horizontal gates: the r_gate_fast bonus is paid in full (no time decay), so braking for them is free
    k_hg_speed: float = 0.0        # per step while the next gate is horizontal and within hg_brake_dist (3D; hgt2 used plan) of it:
    hg_vcap: float = 8.0           # -k * max(0, speed - hg_vcap). sqrt(3 g r) = 6.7-8.5 m/s is the feasible pass speed (hgate_geometry)
    hg_brake_dist: float = 4.0
    hg_vramp: float = 0.0          # > 0: the speed cap of k_hg_speed rises with the 3D distance d to the horizontal gate,
                                   # hg_vcap + hg_vramp * d (a ramp down to hg_vcap at the gate; always satisfiable). 0: flat hg_vcap
    hg_start: float = 0.0          # training: share of resets on courses with a horizontal gate that start hg_start_dist before the
    hg_start_dist: tuple = (8.0, 15.0)   # course's first horizontal gate on its approach line (plan line from the gate before, at that
    hg_start_speed: tuple = (6.0, 10.0)  # gate's height; at most lead-in - 1 m), level, flying along it at hg_start_speed
    hg_start_dive: float = 0.0     # ... of those, this share start before the course's first DIVING horizontal gate instead (if it has
                                   # one; 25 Dec: dives follow a climb, so the first horizontal gate is nearly always a climb)
    k_view_dive: float = 0.0       # dives: view cost on the legs to the flat gates and the exit gate (where k_view is off), toward the
                                   # dive's exit gate 5 instead of the next (flat, underneath) gate: keep looking ahead through the dive,
                                   # as the owner's rolling dives do (runs/dvh_plan.md: gate 5 within 40 deg of his camera 84% of the
                                   # time). Same cone (view_free_deg) and camera axis as k_view. 0 = off (bit-identical)
    k_invert_dive: float = 0.0     # dives: reward per step k * clamp(-(body z . world z), 0, 1) (1 upside down, 0 at knife edge or
                                   # upright) from invert_from metres before the dive's gate 1 (distance to its centre) until the last
                                   # flat gate is passed, then nothing on the leg to gate 5 (room to roll upright for the pull-out).
                                   # The owner's dives are inverted from ~0.3 s before gate 1 to gate 4 (scripts/dive_attitude.py:
                                   # 82% of that time; the dv1 teachers 36-41%, upright through gate 1). 0 = off (bit-identical)
    invert_from: float = 2.0
    k_spin_dive: float = 0.0       # dives: cost per radian of body roll once the net roll since spin_from metres before gate 1
                                   # exceeds 180 deg (before gate 1) or 360 deg (after it, so a roll can be finished either way), until
                                   # gate 5 is passed: no full spins round the dive. 0 = off (bit-identical)
    spin_from: float = 4.0
    k_osc_dive: float = 0.0        # dives: cost per radian of body roll while the TOTAL roll (integral of |roll rate|, back and forth
    osc_free: float = 3.1416       # counted) since spin_from metres before gate 1 exceeds osc_free (one half roll), until gate 1 is
                                   # passed: the teachers rock ~210 deg in roll before gate 1 for a net 30-80 deg. 0 = off
    dive_start: float = 0.0        # dives, training: share of resets on courses with a dive that start 1-1.5 m before the dive's
                                   # gate 1, already rolled over (bank 120-180 deg either way, nose 15-35 deg down) at 6-10 m/s along
                                   # its pass direction tipped 5-15 deg down, 0-0.4 m above its centre: the owner's state there
                                   # (his flights: bank 105-155, nose ~30 deg down, 7.5-9 m/s, sinking 1-2 m/s). 0 = off
    loop_start: float = 0.0        # power loops, training: share of resets on courses with a loop that start just past the looped
    loop_start_speed: tuple = (6.0, 10.0)   # gate's first pass (0.6 m beyond it, level, along its heading) at this speed
    # speed shaping (overnight 23-24 Dec 2026, runs fs1*); 0 = off, bit-identical
    r_gate_fast: float = 0.0       # extra reward on every gate pass, r_gate_fast * exp(-t / gate_tau), t = seconds since the previous
    gate_tau: float = 1.0          # gate was passed (or since the start): a gate bonus that shrinks with the time the leg took
    priv_leg_time: bool = False    # critic only: append that time (s) as a last column, so the value can track the shrinking bonus
    k_fast: float = 0.0            # extra reward per metre closed on the progress target, scaled by speed: k_fast * progress *
    fast_vref: float = 20.0        # min(speed, fast_vcap) / fast_vref (signed: moving away costs at the same rate). Unlike the plain
    fast_vcap: float = 30.0        # progress term it does not telescope: a leg flown at speed v earns k_fast * L * v / fast_vref
    r_lap_fast: float = 0.0        # extra reward on success: r_lap_fast * n_gates * max(0, 1 - (lap / n_gates) / lap_ref), a success
    lap_ref: float = 0.9           # bonus that grows with lap speed, per gate (lap_ref: s per gate at which it is 0). 0 = off.
                                   # Only flights that started at the start (gate0 == 0) get it.
    k_near: float = 0.0            # near-miss cost per step: k_near * max(0, near_clear - c) / near_clear, c = the smallest clearance
    near_clear: float = 0.3        # (m, surface to drone sphere) to the window's obstacles and to the frames of the next and the last
                                   # passed gate. 0 = off (bit-identical)
    k_xt: float = 0.0              # long tracks: cost per step and metre of plan-view distance from the obstacle-aware shortest
                                   # route (dronerl/refpath.py) beyond xt_free. Not potential-based: it makes detours round gaps
                                   # cost something directly. 0 = off (the default, bit-identical to before)
    xt_free: float = 1.0           # m of free play either side of the route, room for the racing line
    mid_start: float = 0.0         # long tracks, training: share of resets that start in flight on the reference route of a
                                   # random leg after the first (with its gates before counted as passed), so that the policy
                                   # experiences lines it would not explore by itself, such as between two obstacles. 0 = off
    mid_frac: tuple = (0.05, 0.6)  # ... where along the leg's route
    mid_speed: tuple = (6.0, 14.0) # ... and how fast, along the route
    route_obs: int = 0             # long tracks: append this many points of the obstacle-aware shortest route ahead of the drone
                                   # to the observation (body frame, /10, after everything else, not normalised). 0 = off
    route_step: float = 2.5        # m along the route between those points
    obst_obs: bool = True          # False: the actor's obstacle features and flags are zeros (the critic still sees them); with
                                   # route_obs the policy then only tracks the planned route ("map + planner + tracker")
    mid_lat: float = 0.0           # ... up to this many metres to either side of the route (uniform), heading unchanged
    route_replan: int = 0          # long tracks with moving obstacles and a reference route (route_obs, k_xt): every this many
                                   # control steps, re-plan the route of the current and next leg from the obstacles' current
                                   # positions (Track.replan; env i at the steps t with t = i mod route_replan). 0 = off: the route
                                   # made when the episode starts is kept (bit-identical to before)
    route_replan_cap: float = 1.0  # ... share of those legs (current + next of the envs due) re-planned per step, legs with a moving
                                   # obstacle first: a fixed-size top-k, so the step stays sync-free. 1 = all; below 1 saves time
                                   # when only some courses move (training with move_share 0.3: 0.5), and a leg missed once waits
                                   # for its env's next turn
    priv_obst_vel: bool = False    # critic only: append the plan-view velocity of the obstacles in the observation slots (body
                                   # frame, m/s; zero when they stand still). The actor never sees obstacle velocities.
    priv_gate_vel: bool = False    # critic only: append the velocities of the next two gates (sliding gates, TrackCfg.mg_share; body
                                   # frame, m/s; zero for gates standing still), after everything else (graft: zero columns). The actor
                                   # sees the gates' corners only, as before
    actor_motion: bool = False     # the actor sees motion (the critic's layout is unchanged; it has priv_obst_vel / priv_gate_vel):
                                   # appended at the END of the actor observation only, body frame, m/s / 5 clamped to +-2: the
                                   # velocities of the next two gates (sliding gates; 0 past the finish or standing still, 6 values)
                                   # and of every obstacle slot of the window (cylinders then boxes, 3 values each, 0 when static or
                                   # off; bobbing boxes vertical). Not normalised (after raw_from). Graft: zero-initialised input
                                   # columns (ppo.graft_wider_inputs), so a loaded checkpoint acts identically at first, and on static
                                   # courses the new columns are 0 (coordinator's decision, 25 Dec 2026: the teacher is privileged;
                                   # students must infer motion from the camera and their GRU). False: bit-identical to before
    xt_moving_off: bool = False    # no cross-track cost (k_xt) on a leg with a moving obstacle or a sliding gate (Track.leg_moving): the
                                   # live route (route_replan) is planned from where things are now, so it can lead into where they will
                                   # be; dodging is left to the obstacle observations and the crash penalty. False: as before
    gate_time: float = 0.0         # s: a flight that passes no gate for this long ends as MISSED_GATE. 0 = off, except on courses in
                                   # crossover mode (gate pairs / decoys, CourseCfg.wrong_gate), where it is cross_gate_time
    cross_gate_time: float = 5.0   # ... bounds the loop back to a partner gate (course.py, partner exemption)
    cam_uptilt_deg: float = 45.0   # the nose is far down at speed; 45 deg sees the gate most often
    view_free_deg: float = 40.0    # no view cost while the target is within this angle of the camera axis
    # safety knob (26 Dec 2026, owner: "0 = no safety, reward speed over everything; 1 = safest"). Each episode gets a value s in
    # [0, 1], constant through the flight; it is the LAST column of the actor observation and of the critic input (after raw_from:
    # not normalised; ppo.graft_wider_inputs gives old checkpoints a zero column, so they act identically at any s). The reward terms
    # below are multiplied per env by m(s) = lo^(1-2s) for s <= 0.5 and hi^(2s-1) above (geometric through 1 at s = 0.5, so s = 0.5
    # is exactly the reward without the knob). The success rule, gate and finish bonuses never change: s = 0 still has to finish.
    safety: bool = False           # False: no column, no draw, bit-identical to before
    safety_fixed: float = -1.0     # >= 0: every episode gets this value (evaluation, deployment); < 0: drawn per episode
    safety_ends: float = 0.2       # ... drawn: this share of episodes at exactly 0 or 1 (half each), the rest uniform in [0, 1]
    safety_obs: float = 0.0        # the observed column: 0 = s itself; k > 0 = k (2s - 1), centred and larger (Adam moves each weight by
                                   # ~lr per step, so a raw [0, 1] column shifted behaviour slowly: sf1a at iteration 100 flew the same at
                                   # s = 0 and 1). The graft is exact either way (zero column); env.safety is always s itself
    sf_crash: tuple = (0.5, 2.0)   # (lo, hi) multipliers at s = 0 and s = 1: crash / miss penalty
    sf_time: tuple = (2.5, 0.7)    # time cost per step
    sf_smooth: tuple = (0.7, 2.0)  # smoothness cost (k_smooth)
    sf_rate: tuple = (0.7, 2.0)    # body-rate cost (k_rate)
    sf_near: tuple = (0.3, 2.5)    # near-miss cost (k_near)
    sf_clear: tuple = (0.5, 1.0)   # near-miss distance (near_clear). Not above 1: a centred gate pass has 0.59 m clearance to the
                                   # frame, and near_clear 0.6 is already at that limit (a wider margin would tax every gate)
    # dense terms at the two ends only (weights max(0, 1 - 2s) and max(0, 2s - 1): 0 at s = 0.5, so the old reward stays exact). The
    # multipliers above barely separate the ends: most of a crash's cost is the gate and finish reward it loses, the same at every s,
    # and the discount already sets the time preference (sf1a learned almost nothing from the knob in 200 iterations)
    sf_fast: float = 0.0           # + sf_fast * max(0, 1 - 2s) * progress * min(speed, fast_vcap) / fast_vref per step (not after the last
                                   # gate): speed-weighted progress, "reward speed" at s = 0. 0 = off
    sf_slow: float = 0.0           # - sf_slow * max(0, 2s - 1) * max(0, speed - sf_vsafe) per step: a speed cost toward s = 1. 0 = off
    sf_vsafe: float = 14.0         # m/s
    # disturbances at randomize = 1
    push_prob: float = 0.004       # per step
    push_dv: float = 1.5           # m/s
    push_dw: float = 3.0           # rad/s


STAT_NAMES = ["episodes", "success", "gate1", "gate2", "crash", "miss", "timeout", "lap_sum", "ret_sum", "len_sum", "top_speed_sum", "hard_episodes", "hard_success", "passed_sum", "goal_sum",
              "demo_episodes", "demo_success"]
HIST = 4  # previous actions in the observation, covers the actuation latency
SF_KEYS = ("sf_crash", "sf_time", "sf_smooth", "sf_rate", "sf_near", "sf_clear")    # columns of RaceEnv.sf_mult


def safety_feature(s, cfg):
    """The knob as the networks see it (last input column): s itself (cfg.safety_obs <= 0) or safety_obs * (2s - 1)."""
    return s if cfg.safety_obs <= 0 else cfg.safety_obs * (2 * s - 1)


def safety_mult(s, lo, hi):
    """Reward multiplier for safety s (tensor in [0, 1]): lo^(1-2s) for s <= 0.5, hi^(2s-1) above; exactly 1 at s = 0.5."""
    e = 2 * s - 1
    return torch.exp(torch.where(e < 0, -e * math.log(lo), e * math.log(hi)))


class RaceEnv:
    def __init__(self, num_envs, device="mps", cfg=None, course_cfg=None, params=None, seed=0, auto_reset=True):
        self.n, self.device = num_envs, torch.device(device)
        self.cfg = cfg or EnvCfg()
        self.sim = QuadSim(num_envs, device, params or QuadParams(), dt=self.cfg.dt, seed=seed)
        self.long = isinstance(course_cfg, TrackCfg)
        if self.cfg.k_xt > 0 or self.cfg.mid_start > 0 or self.cfg.route_obs > 0:
            assert self.long, "the cross-track reward and mid-course starts need a long track"
            course_cfg = dataclasses.replace(course_cfg, ref_path=True)
        self.course = (Track if self.long else Course)(num_envs, device, course_cfg or CourseCfg(), seed=seed + 1)
        self.ticks = 0
        self._replan_tick = 0          # route_replan rotation (counts every step, also without auto_reset)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed + 2)
        self.auto_reset = auto_reset
        n, d = num_envs, self.device
        self.max_difficulty = 0.0      # curriculum, set by the trainer
        self.crash_scale = 1.0         # scales crash and smoothness costs, set by set_curriculum
        self.retry_prob = 0.0          # chance that a failed layout is flown again (training only)
        self.retry = torch.zeros(n, dtype=torch.bool, device=d)
        self.demo = None               # DemoStarts (demostarts.py): training resets into recorded states, long tracks only
        self.demo_prob = 0.0           # ... with this probability per reset
        self.from_demo = torch.zeros(n, dtype=torch.bool, device=d)    # episodes that began in a recorded state (not in the stats)
        self.fixed_difficulty = None   # evaluation: every env at this level
        self.next_gate = torch.zeros(n, dtype=torch.long, device=d)
        self.goal = self.course.goal()
        self.steps = torch.zeros(n, dtype=torch.long, device=d)
        self.since_g2 = torch.zeros(n, dtype=torch.long, device=d)
        gt = self.cfg.gate_time or (self.cfg.cross_gate_time if getattr(self.course.cfg, "wrong_gate", False) else 0.0)
        self.gate_steps = int(round(gt / self.cfg.dt))     # 0 = no per-gate time limit
        self.since_gate = torch.zeros(n, dtype=torch.long, device=d)
        self.leg_steps = torch.zeros(n, dtype=torch.long, device=d)     # steps since the last gate pass (r_gate_fast)
        self.hist = torch.zeros(n, HIST, 4, device=d)
        self.level = torch.zeros(n, device=d)
        self.lap = torch.zeros(n, device=d)
        self.ret = torch.zeros(n, device=d)
        self.top_speed = torch.zeros(n, device=d)
        self.stats = torch.zeros(len(STAT_NAMES), device=d)
        self.safety = torch.full((n,), 0.5, device=d)               # safety knob per env (EnvCfg.safety), redrawn at every reset
        self.sf_mult = torch.ones(n, len(SF_KEYS), device=d)        # its reward multipliers, columns SF_KEYS
        self.sgen = torch.Generator(device=self.device)            # own generator: the knob leaves every other random stream unchanged
        self.sgen.manual_seed(seed + 5)
        g = self.course.cfg.gate_half
        self.corners = torch.tensor([[0, g, g], [0, -g, g], [0, -g, -g], [0, g, -g]], device=d)
        up = torch.deg2rad(torch.tensor(self.cfg.cam_uptilt_deg))
        self.cos_free = float(torch.cos(torch.deg2rad(torch.tensor(self.cfg.view_free_deg))))
        self.cam_axis = torch.tensor([torch.cos(up), 0.0, torch.sin(up)], device=d)
        from .metal import compiled     # torch.compile of the per-step tensor code with DRONERL_COMPILE=1 (MPS), else unchanged
        self.observe = compiled(self.observe, self.device)
        self.course.check = compiled(self.course.check, self.device)
        self._outcome = compiled(self._outcome, self.device)
        self._reset_states_pure = compiled(self._reset_states_pure, self.device)
        self.reset_mask(torch.ones(n, dtype=torch.bool, device=d))
        obs, priv = self.observe()
        self.obs_dim, self.priv_dim, self.act_dim = obs.shape[1], priv.shape[1], 4

    def set_curriculum(self, difficulty):
        self.max_difficulty = difficulty
        self.crash_scale = 0.25 + 0.75 * min(1.0, difficulty / max(self.cfg.crash_ramp, 1e-6))
        if self.long and self.auto_reset:
            self.renew_bank()

    def renew_bank(self):
        k = self.cfg.bank_size
        u = self._rand(k)
        self.course.build_bank(torch.where(self._rand(k) < 0.5, torch.ones_like(u), u) * self.max_difficulty)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.device, generator=self.gen)

    def reset_mask(self, mask, failed=None):
        n = self.n
        if self.fixed_difficulty is not None:
            lvl = torch.full((n,), float(self.fixed_difficulty), device=self.device)
        elif self.long and self.course.bank is not None:
            lvl = self.course.pick()
        else:
            u = self._rand(n)
            lvl = torch.where(self._rand(n) < 0.5, torch.ones_like(u), u) * self.max_difficulty
        again = torch.zeros_like(mask)
        if failed is not None and self.retry_prob > 0:
            again = mask & failed & (self._rand(n) < self.retry_prob)   # keep layout and level, redraw everything else
        self.retry = torch.where(mask, again, self.retry)
        self.level = torch.where(mask & ~again, lvl, self.level)
        if self.cfg.safety:
            self._draw_safety(mask)
        self.course.reset(mask & ~again, self.level)
        st = self.course.state
        self.goal = self.course.goal()
        # Random draws first, in the order the code below used to make them (env generator: r, then the mid-start draw; the
        # simulator's own generator: its reset draws), so that the rest is pure tensor code, compiled with DRONERL_COMPILE=1.
        r = self._rand(n, 7)
        u_mid = self._rand(n, 5 if self.cfg.mid_lat > 0 else 4) if self.cfg.mid_start > 0 and self.long and self.auto_reset else None
        loop_s = self.cfg.loop_start > 0 and self.long and self.auto_reset and getattr(self.course, "loops", False)
        dive_s = self.cfg.dive_start > 0 and self.long and self.auto_reset and getattr(self.course, "dive", False)
        hg_s = self.cfg.hg_start > 0 and self.long and self.auto_reset and getattr(self.course, "dive", False)
        if loop_s or dive_s or hg_s:  # these starts draw in between: the original order, uncompiled
            self._reset_states(mask, r, u_mid, None, loop_s, dive_s, hg_s)
        else:
            self._reset_states_pure(mask, r, u_mid, self.sim.reset_draws())
        use = torch.zeros_like(mask)
        if self.demo is not None and self.demo_prob > 0:
            use = mask & ~again & (self._rand(n) < self.demo_prob)
            self._demo_reset(use)
        self.from_demo = torch.where(mask, use, self.from_demo)
        if self.long:
            self.course.advance(self.steps * self.cfg.dt)      # moving obstacles: back to their positions at time 0

    def _draw_safety(self, mask):
        """New safety values for the envs in mask (EnvCfg.safety_fixed, or drawn: safety_ends at exactly 0 or 1, else uniform)."""
        c = self.cfg
        if c.safety_fixed >= 0:
            s = torch.full((self.n,), float(c.safety_fixed), device=self.device)
        else:
            u = torch.rand(self.n, 3, device=self.device, generator=self.sgen)
            s = torch.where(u[:, 0] < c.safety_ends, (u[:, 1] < 0.5).float(), u[:, 2])
        self.set_safety(s, mask)

    def set_safety(self, s, mask=None):
        """Set the knob (N,) in [0, 1] of the envs in mask (default all) and their reward multipliers. Takes effect from the next
        observation and step; callers may use it mid-flight (e.g. a pilot switching modes)."""
        s = s.clamp(0, 1)
        m = torch.stack([safety_mult(s, *getattr(self.cfg, k)) for k in SF_KEYS], 1)
        if mask is None:
            self.safety, self.sf_mult = s, m
        else:
            self.safety = torch.where(mask, s, self.safety)
            self.sf_mult = torch.where(mask[:, None], m, self.sf_mult)

    def _reset_states(self, mask, r, u_mid, draws, loop_s=False, dive_s=False, hg_s=False):
        """reset_mask from the start pose on: start state, simulator reset and per-episode counters of the envs in mask. r (N,7) and
        u_mid are the env generator's draws, draws the simulator's (QuadSim.reset_draws; None: drawn in sim.reset)."""
        n = self.n
        st = self.course.state
        r = r * 2 - 1
        amp = 0.3 + 0.7 * self.level
        pos0, vel0, yaw0 = st.start_pos, r[:, 3:6] * 0.5 * amp[:, None], st.start_yaw
        gate0 = torch.zeros_like(self.steps)
        if u_mid is not None:
            pos0, vel0, yaw0, gate0 = self._mid_start(mask, pos0, vel0, yaw0, u_mid)
        if loop_s:
            pos0, vel0, yaw0, gate0 = self._loop_start(pos0, vel0, yaw0, gate0)
        if hg_s:
            pos0, vel0, yaw0, gate0 = self._hg_start(pos0, vel0, yaw0, gate0)
        roll0, pitch0 = r[:, 0] * 0.2 * amp, r[:, 1] * 0.2 * amp
        if dive_s:
            pos0, vel0, yaw0, gate0, roll0, pitch0 = self._dive_start(pos0, vel0, yaw0, gate0, roll0, pitch0)
        quat = quat_from_euler(roll0, pitch0, yaw0 + r[:, 2] * 0.3 * amp)
        self.sim.reset(mask, pos0, vel0, quat, randomize=self.level, draws=draws)
        a0 = torch.zeros(n, 4, device=self.device)
        a0[:, 0] = self.sim.hover_action()
        self.hist = torch.where(mask[:, None, None], a0[:, None].expand(-1, HIST, -1), self.hist)
        zl = torch.zeros_like(self.steps)
        zf = torch.zeros_like(self.ret)
        self.next_gate = torch.where(mask, gate0, self.next_gate)
        self.gate0 = torch.where(mask, gate0, getattr(self, "gate0", torch.zeros_like(self.steps)))   # first gate (mid/loop/dive starts)
        self.steps = torch.where(mask, zl, self.steps)
        self.since_g2 = torch.where(mask, zl, self.since_g2)
        self.since_gate = torch.where(mask, zl, self.since_gate)
        self.leg_steps = torch.where(mask, zl, self.leg_steps)
        if self.cfg.pl3_shape:
            self.pl3_wp = torch.where(mask, False, getattr(self, "pl3_wp", torch.zeros_like(mask)))
        if self.cfg.loop_shape:
            self.loop_up = torch.where(mask, False, getattr(self, "loop_up", torch.zeros_like(mask)))
        if self.cfg.dive_shape:
            self.dive_wp_leg = torch.where(mask, -1, getattr(self, "dive_wp_leg", torch.full_like(self.steps, -1)))
        if self.cfg.k_spin_dive > 0:
            self.dive_roll = torch.where(mask, 0.0, getattr(self, "dive_roll", torch.zeros_like(self.ret)))
        if self.cfg.k_osc_dive > 0:
            self.dive_osc = torch.where(mask, 0.0, getattr(self, "dive_osc", torch.zeros_like(self.ret)))
        self.lap = torch.where(mask, zf, self.lap)
        self.ret = torch.where(mask, zf, self.ret)
        self.top_speed = torch.where(mask, zf, self.top_speed)

    def _reset_states_pure(self, mask, r, u_mid, draws):
        self._reset_states(mask, r, u_mid, draws)

    def _demo_reset(self, use):
        """Envs where use is True continue a recorded flight: its course, and the state of a sample drawn by self.demo."""
        d, st = self.demo, self.course.state
        if not getattr(d, "_ready", False):                    # once: recorded courses move as they did when flown
            if isinstance(d.layout, MovingTrackState):
                if not self.course.moving:
                    raise ValueError("recorded flights have moving obstacles or gates but the training courses are still: "
                                     "train with --track move_share>0 (or mg_share / vmove_share)")
                self.course.vbox = self.course.vbox or bool((d.layout.box_zmv[..., 0] != 0).any())
                self.course.mgates = self.course.mgates or bool((d.layout.gate_mv[..., :3] != 0).any())
            elif self.course.moving:                           # still recorded courses: no motion in the moving training state
                d.layout = as_moving(d.layout)
            d._ready = True
        i = d.sample(self.n, self.gen)
        f = d.flight[i]
        for k, v in vars(d.layout).items():
            o = getattr(st, k)
            setattr(st, k, torch.where(use.view(-1, *([1] * (o.dim() - 1))), v[f], o))
        self.goal = self.course.goal()
        if getattr(self.course, "ref", None) is not None:      # the reference route of the recorded courses, computed once per flight
            if getattr(d, "ref", None) is None:
                d.ref = self.course._ref(d.layout)
            self.course.ref = torch.where(use.view(-1, 1, 1, 1), d.ref[f], self.course.ref)
        # moving courses: reset_mask then calls course.advance(steps dt), which puts obstacles and gates where they were at this sample
        self.sim.set_state(use, d.state[i], keys=self.sim.DYNAMIC)
        self.hist = torch.where(use[:, None, None], d.hist[i], self.hist)
        self.next_gate = torch.where(use, d.next_gate[i], self.next_gate)
        self.steps = torch.where(use, d.steps[i], self.steps)
        self.since_g2 = torch.where(use, d.since[i], self.since_g2)

    def _mid_start(self, mask, pos0, vel0, yaw0, u):
        """Replace the start of a share of the resets by a point on the reference route of leg k >= 1, flying along it.
        u: the (N,5) (or (N,4) without mid_lat) uniform draw, made by reset_mask."""
        c, st, n = self.cfg, self.course.state, self.n
        ar = torch.arange(n, device=self.device)
        mid = (u[:, 0] < c.mid_start) & (self.goal >= 2)
        k = torch.minimum(1 + (u[:, 1] * (self.goal - 1).float()).long(), self.goal - 1)
        if getattr(self.course, "loops", False):   # no mid-leg start on a power loop (the leg has no route)
            from .track import loop_legs
            mid = mid & ~loop_legs(st).gather(1, k[:, None])[:, 0]
        if getattr(self.course, "pl3", False):     # nor inside a three-gate power loop
            from .track import pl3_legs
            mid = mid & ~pl3_legs(st).gather(1, k[:, None])[:, 0]
        if getattr(self.course, "dive", False):    # nor inside a dive
            from .track import dive_legs
            mid = mid & ~dive_legs(st).gather(1, k[:, None])[:, 0]
        ref = self.course.ref[ar, k]                                            # (N,K,2)
        seg = ref[:, 1:] - ref[:, :-1]
        sl = seg.norm(dim=-1)
        cum = sl.cumsum(1)
        L = cum[:, -1].clamp(min=1e-3)
        f = c.mid_frac[0] + (c.mid_frac[1] - c.mid_frac[0]) * u[:, 2]
        s = f * L
        j = (cum < s[:, None]).sum(1).clamp(max=seg.shape[1] - 1)
        lj = sl[ar, j].clamp(min=1e-6)
        t = ((s - (cum[ar, j] - sl[ar, j])) / lj).clamp(0, 1)
        dirn = seg[ar, j] / lj[:, None]
        xy = ref[ar, j] + t[:, None] * seg[ar, j]
        if c.mid_lat > 0:
            xy = xy + (c.mid_lat * (2 * u[:, 4:5] - 1)) * torch.stack((-dirn[:, 1], dirn[:, 0]), 1)
        zb = st.gate_pos[ar, k, 2]
        za = torch.where(k > 0, st.gate_pos[ar, (k - 1).clamp(min=0), 2], st.start_pos[:, 2])
        z = za + (zb - za) * f
        speed = c.mid_speed[0] + (c.mid_speed[1] - c.mid_speed[0]) * u[:, 3]
        vel = torch.cat((dirn * speed[:, None], ((zb - za) / L * speed)[:, None]), 1)
        m = mid[:, None]
        return (torch.where(m, torch.cat((xy, z[:, None]), 1), pos0), torch.where(m, vel + vel0, vel0),
                torch.where(mid, torch.atan2(dirn[:, 1], dirn[:, 0]), yaw0), torch.where(mid, k, torch.zeros_like(k)))

    def _dive_start(self, pos0, vel0, yaw0, gate0, roll0, pitch0):
        """A dive_start share of resets on courses with a dive begin 1-1.5 m before the dive's gate 1, rolled over, nose down,
        flying through it (EnvCfg.dive_start), with gate 1 as the next gate."""
        from .track import dive_legs
        c, st, n = self.cfg, self.course.state, self.n
        u = self._rand(n, 8)
        dl = dive_legs(st)
        k = (dl.float().argmax(1) - 1).clamp(min=0)                            # gate 1 of the dive
        use = (u[:, 0] < c.dive_start) & dl.any(1)
        g = st.gate_pos.gather(1, k[:, None, None].expand(-1, 1, 3))[:, 0]
        y = st.gate_yaw.gather(1, k[:, None])[:, 0]
        d = torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), 1)
        lat = torch.stack((-y.sin(), y.cos(), torch.zeros_like(y)), 1)
        p = g - (1.0 + 0.5 * u[:, 1:2]) * d + (0.6 * u[:, 2:3] - 0.3) * lat
        p = p + torch.stack((torch.zeros_like(y), torch.zeros_like(y), 0.4 * u[:, 3]), 1)
        sp, dn = 6.0 + 4.0 * u[:, 4], math.radians(5.0) + math.radians(10.0) * u[:, 5]
        v = sp[:, None] * (dn.cos()[:, None] * d - dn.sin()[:, None] * torch.tensor([0.0, 0.0, 1.0], device=self.device))
        bank = (math.radians(120.0) + math.radians(60.0) * u[:, 6]) * torch.where(u[:, 7] < 0.5, -1.0, 1.0)
        nose = math.radians(15.0) + math.radians(20.0) * u[:, 5]
        m = use[:, None]
        return (torch.where(m, p, pos0), torch.where(m, v, vel0), torch.where(use, y, yaw0), torch.where(use, k, gate0),
                torch.where(use, bank, roll0), torch.where(use, nose, pitch0))

    def _hg_start(self, pos0, vel0, yaw0, gate0):
        """A hg_start share of resets on courses with a horizontal gate begin on the approach to the first one (EnvCfg.hg_start):
        hg_start_dist before it in plan (at most its lead-in - 1 m, at least 1 m) on the line from the gate before (or the start),
        at that gate's height, flying level along the line at hg_start_speed; the horizontal gate is the next gate."""
        from .track import hgates
        c, st, n = self.cfg, self.course.state, self.n
        u = self._rand(n, 3)
        h = hgates(st)
        k = h.float().argmax(1)
        use = (u[:, 0] < c.hg_start) & h.any(1)
        if c.hg_start_dive > 0:      # separate draw, so configs without it keep their random stream
            hd = h & (st.gate_pitch < 0)
            k = torch.where((self._rand(n, 1)[:, 0] < c.hg_start_dive) & hd.any(1), hd.float().argmax(1), k)
        g = st.gate_pos.gather(1, k[:, None, None].expand(-1, 1, 3))[:, 0]
        prev = torch.where((k > 0)[:, None], st.gate_pos.gather(1, (k - 1).clamp(min=0)[:, None, None].expand(-1, 1, 3))[:, 0], st.start_pos)
        dxy = g[:, :2] - prev[:, :2]
        lead = dxy.norm(dim=1).clamp(min=1e-3)
        dirn = dxy / lead[:, None]
        d = torch.minimum(c.hg_start_dist[0] + (c.hg_start_dist[1] - c.hg_start_dist[0]) * u[:, 1], (lead - 1.0).clamp(min=1.0))
        p = torch.cat((g[:, :2] - d[:, None] * dirn, prev[:, 2:3]), 1)
        sp = c.hg_start_speed[0] + (c.hg_start_speed[1] - c.hg_start_speed[0]) * u[:, 2]
        v = torch.cat((dirn * sp[:, None], torch.zeros_like(sp[:, None])), 1)
        m = use[:, None]
        return (torch.where(m, p, pos0), torch.where(m, v, vel0), torch.where(use, torch.atan2(dirn[:, 1], dirn[:, 0]), yaw0),
                torch.where(use, k, gate0))

    def _loop_start(self, pos0, vel0, yaw0, gate0):
        """A loop_start share of resets on courses with a power loop begin 0.6 m past the looped gate, flying level along its heading
        at loop_start_speed, with the second visit as the next gate."""
        from .track import loop_legs
        c, st, n = self.cfg, self.course.state, self.n
        u = self._rand(n, 2)
        ll = loop_legs(st)
        k = ll.float().argmax(1).long()                                       # loop leg (second visit); 0 if none
        use = (u[:, 0] < c.loop_start) & ll.any(1)
        g = st.gate_pos.gather(1, k[:, None, None].expand(-1, 1, 3))[:, 0]
        y = st.gate_yaw.gather(1, k[:, None])[:, 0]
        d = torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), 1)
        v = c.loop_start_speed[0] + (c.loop_start_speed[1] - c.loop_start_speed[0]) * u[:, 1]
        m = use[:, None]
        return (torch.where(m, g + 0.6 * d, pos0), torch.where(m, v[:, None] * d + vel0, vel0), torch.where(use, y, yaw0),
                torch.where(use, k, gate0))

    def _pl3_target(self, gate):
        """Progress target inside a three-gate power loop (EnvCfg.pl3_shape): on the legs to x+1 and x+2, first the point r before the
        gate on its approach side (r = half the height between the leg's two gates), until the drone comes within max(0.6, r / 2)
        of it (self.pl3_wp, kept until the leg ends), then the gate. Telescoping: switching targets adds no reward."""
        from .track import pl3_legs
        st = self.course.state
        k = torch.minimum(self.next_gate, self.goal - 1)
        on = pl3_legs(st).gather(1, k[:, None])[:, 0] & (self.next_gate < self.goal)
        prev = st.gate_pos.gather(1, (k - 1).clamp(min=0)[:, None, None].expand(-1, 1, 3))[:, 0]
        r = ((gate[:, 2] - prev[:, 2]).abs() / 2).clamp(min=0.86)
        y = st.gate_yaw.gather(1, k[:, None])[:, 0]
        wp = gate - r[:, None] * torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), 1)
        got = getattr(self, "pl3_wp", torch.zeros_like(on))
        self.pl3_wp = on & (got | ((self.sim.pos - wp).norm(dim=1) < torch.clamp(r / 2, min=0.6)))
        return torch.where((on & ~self.pl3_wp)[:, None], wp, gate)

    def _dive_target(self, gate):
        """Progress target inside a dive (EnvCfg.dive_shape): on the legs to gates 2-5, first the point dive_wp (at most half the leg)
        before the gate along minus its pass direction, until the drone comes within 0.4 m of it (self.dive_wp_leg = that leg, so the
        flag ends with the leg), then the gate. Telescoping: switching targets adds no reward."""
        from .course import gate_axes
        from .track import dive_legs
        st = self.course.state
        k = torch.minimum(self.next_gate, self.goal - 1)
        on = dive_legs(st).gather(1, k[:, None])[:, 0] & (self.next_gate < self.goal)
        prev = st.gate_pos.gather(1, (k - 1).clamp(min=0)[:, None, None].expand(-1, 1, 3))[:, 0]
        prev = torch.where((k == 0)[:, None], st.start_pos, prev)     # leg 0 starts at the start (only reached by hg_wp below)
        x = gate_axes(*(a.gather(1, k[:, None])[:, 0] for a in (st.gate_yaw, st.gate_pitch, st.gate_roll)))[0]
        wp0, tol = torch.full_like(gate[:, 0], self.cfg.dive_wp), torch.full_like(gate[:, 0], 0.4)
        if self.cfg.hg_wp > 0:                      # horizontal gates: a deeper point on the pass axis (EnvCfg.hg_wp)
            from .track import hgates
            ish = hgates(st).gather(1, k[:, None])[:, 0]
            on = on | (ish & (self.next_gate < self.goal))  # also a horizontal gate as the first gate (dive_legs skips leg 0)
            wp0 = torch.where(ish, self.cfg.hg_wp, wp0)
            tol = torch.where(ish, self.cfg.hg_wp_tol, tol)
        r = torch.minimum(wp0, (gate - prev).norm(dim=1) / 2)
        if self.cfg.hg_wp > 0 and self.cfg.hg_wp_angle != 90.0:     # slanted approach line on horizontal gates
            dxy = gate[:, :2] - prev[:, :2]
            uh = torch.cat((dxy / dxy.norm(dim=1, keepdim=True).clamp(min=1e-3), torch.zeros_like(dxy[:, :1])), 1)
            th = math.radians(self.cfg.hg_wp_angle)
            xs = math.cos(th) * uh + math.sin(th) * torch.sign(x[:, 2:3]) * torch.tensor([0.0, 0.0, 1.0], device=x.device)
            x = torch.where(ish[:, None], xs, x)
        wp = gate - r[:, None] * x
        got = on & ((self.sim.pos - wp).norm(dim=1) < tol)
        self.dive_wp_leg = torch.where(got, k, self.dive_wp_leg)
        return torch.where((on & (self.dive_wp_leg != k))[:, None], wp, gate)

    def _loop_target(self, gate):
        """Progress target on a power-loop leg (EnvCfg.loop_shape): the top of the loop until the drone has climbed to 1.5 radii
        above the gate (self.loop_up, kept until the leg ends), then the gate. Telescoping: switching targets adds no reward."""
        from .track import loop_legs
        st = self.course.state
        k = torch.minimum(self.next_gate, self.goal - 1)
        on = loop_legs(st).gather(1, k[:, None])[:, 0] & (self.next_gate < self.goal)
        r = ((self.course.cfg.bounds_hi[2] - 0.5 - gate[:, 2]) / 2).clamp(1.5, 3.0)
        top = gate + torch.stack((torch.zeros_like(r), torch.zeros_like(r), 2 * r), 1)
        self.loop_up = on & (self.loop_up | (self.sim.pos[:, 2] > gate[:, 2] + 1.5 * r))
        return torch.where((on & ~self.loop_up)[:, None], top, gate)

    def route_ahead(self):
        """(N,route_obs,3) world points every route_step metres along the reference route ahead of the drone: on the route of
        the leg being flown, from the point closest to the drone, continuing onto the next leg's route. Heights vary linearly
        along each leg between its end heights. Points beyond the end of the next leg stay at its end."""
        c, st, n = self.cfg, self.course.state, self.n
        ar = torch.arange(n, device=self.device)
        leg = torch.minimum(self.next_gate, self.goal - 1)
        nxt = torch.minimum(leg + 1, self.goal - 1)
        ra, rb = self.course.ref[ar, leg], self.course.ref[ar, nxt]               # (N,K,2)
        K = ra.shape[1]
        z = st.gate_pos[..., 2]
        z0 = torch.where(leg > 0, z[ar, (leg - 1).clamp(min=0)], st.start_pos[:, 2])
        z1, z2 = z[ar, leg], z[ar, nxt]

        def heights(r, za, zb):
            d = (r[:, 1:] - r[:, :-1]).norm(dim=-1)
            cum = torch.cat([torch.zeros_like(d[:, :1]), d.cumsum(1)], 1)
            return za[:, None] + (zb - za)[:, None] * cum / cum[:, -1:].clamp(min=1e-6)

        pts = torch.cat([torch.cat([ra, heights(ra, z0, z1)[..., None]], -1),
                         torch.cat([rb, heights(rb, z1, z2)[..., None]], -1)], 1)  # (N,2K,3)
        seg = pts[:, 1:] - pts[:, :-1]
        sl = seg[..., :2].norm(dim=-1)                                            # plan-view lengths (N,2K-1)
        cum = sl.cumsum(1)
        # closest point on the current leg's route (its first K-1 segments)
        a, d = pts[:, :K - 1, :2], seg[:, :K - 1, :2]
        p = self.sim.pos[:, None, :2]
        t = (((p - a) * d).sum(-1) / d.square().sum(-1).clamp(min=1e-12)).clamp(0, 1)
        dist = (p - (a + t[..., None] * d)).norm(dim=-1)
        j = dist.argmin(1)
        s0 = cum[ar, j] - sl[ar, j] * (1 - t[ar, j])
        tgt = s0[:, None] + c.route_step * torch.arange(1, c.route_obs + 1, device=self.device)          # (N,P)
        tgt = torch.minimum(tgt, cum[:, -1:])
        k = (cum[:, None] < tgt[..., None]).sum(-1).clamp(max=seg.shape[1] - 1)                          # (N,P)
        lk = sl.gather(1, k)
        f = ((tgt - (cum.gather(1, k) - lk)) / lk.clamp(min=1e-6)).clamp(0, 1)
        base = pts.gather(1, k[..., None].expand(-1, -1, 3))
        return base + f[..., None] * seg.gather(1, k[..., None].expand(-1, -1, 3))

    def _dive_attitude(self, R, tpos):
        """(EnvCfg.k_invert_dive, k_spin_dive) after a step, next_gate updated: (inverted reward (N,) in [0, 1], roll cost (N,) in
        rad this step, oscillation cost (N,) in rad this step). Windows by the next gate: gate 1 of a dive (the gate before the first flat one) within invert_from /
        spin_from of its centre, a flat gate, or (spin only) gate 5."""
        from .track import dive_legs, flat_gates
        c, st = self.cfg, self.course.state
        G = st.gate_yaw.shape[1]
        ng = torch.minimum(self.next_gate, torch.full_like(self.next_gate, G - 1))
        left = self.next_gate < self.goal
        flat = flat_gates(st).gather(1, ng[:, None])[:, 0] & left
        legs = dive_legs(st)
        g1 = legs.gather(1, (ng + 1).clamp(max=G - 1)[:, None])[:, 0] & (ng + 1 < G) & ~flat & left
        g5 = legs.gather(1, ng[:, None])[:, 0] & ~flat & left
        d = (torch.gather(tpos, 1, self.next_gate[:, None, None].expand(-1, 1, 3))[:, 0] - self.sim.pos).norm(dim=1)
        inv = torch.where((g1 & (d < c.invert_from)) | flat, (-R[:, 2, 2]).clamp(0, 1), 0.0)
        spin, osc = torch.zeros_like(inv), torch.zeros_like(inv)
        if c.k_osc_dive > 0:
            pre = g1 & (d < c.spin_from)
            da = (self.sim.omega[:, 0] * c.dt).abs()
            self.dive_osc = torch.where(pre, self.dive_osc + da, 0.0)
            osc = torch.where(pre & (self.dive_osc > c.osc_free), da, 0.0)
        if c.k_spin_dive > 0:
            on = (g1 & (d < c.spin_from)) | flat | g5
            dr = self.sim.omega[:, 0] * c.dt
            self.dive_roll = torch.where(on, self.dive_roll + dr, 0.0)
            free = torch.where(g1, math.pi, 2 * math.pi)
            spin = torch.where(on & (self.dive_roll.abs() > free), dr.abs(), 0.0)
        return inv, spin, osc

    def _targets(self):
        """Centres (N,G+2,3) and yaws (N,G+2): the gates in order, then two virtual points straight beyond the last one."""
        st = self.course.state
        if self.long:
            n, G = self.goal[:, None], st.gate_yaw.shape[1]
            k = torch.arange(G + 2, device=self.device)[None]
            i = torch.minimum(k, n - 1)
            yaw = st.gate_yaw.gather(1, i)
            past = (k - n + 1).clamp(min=0)
            away = torch.where(past > 0, self.cfg.virtual_dist + 2.0 * (past - 1), 0.0)[..., None]
            dirn = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], -1)
            return st.gate_pos.gather(1, i[..., None].expand(-1, -1, 3)) + away * dirn, yaw
        y2 = st.gate_yaw[:, 1]
        dirn = torch.stack([torch.cos(y2), torch.sin(y2), torch.zeros_like(y2)], -1)
        v1 = st.gate_pos[:, 1] + dirn * self.cfg.virtual_dist
        pos = torch.cat([st.gate_pos, v1[:, None], (v1 + dirn * 2)[:, None]], 1)
        return pos, torch.cat([st.gate_yaw, y2[:, None], y2[:, None]], 1)

    def observe(self):
        s = self.sim
        st = self.course.window(self.next_gate, s.pos) if isinstance(self.course, Track) else self.course.window(self.next_gate)
        R = quat_to_mat(s.quat)                       # body -> world
        wb = lambda v: torch.matmul(v, R)             # (N,K,3) world vectors -> body (v^T R)
        tpos, tyaw = self._targets()
        ng = self.next_gate
        idx = torch.stack([ng, ng + 1], 1)
        c = torch.gather(tpos, 1, idx[..., None].expand(-1, -1, 3))
        y = torch.gather(tyaw, 1, idx)
        k = self.corners
        if getattr(self.course, "tilted", False):    # tilted gates: corner = centre + y * left edge + z * top edge (course.to_gate)
            full = self.course.state
            gi = torch.minimum(idx, self.goal[:, None] - 1)                     # targets past the finish share its (upright) frame
            _, ay, az = gate_axes(y, full.gate_pitch.gather(1, gi), full.gate_roll.gather(1, gi))     # (N,2,3)
            cw = c[:, :, None] + k[None, None, :, 1:2] * ay[:, :, None] + k[None, None, :, 2:3] * az[:, :, None]   # (N,2,4,3)
        else:
            cy, sy = torch.cos(y)[..., None], torch.sin(y)[..., None]
            cw = torch.stack([c[..., 0:1] - sy * k[:, 1], c[..., 1:2] + cy * k[:, 1], c[..., 2:3] + k[:, 2]], -1)  # (N,2,4,3)
        corners = wb((cw - s.pos[:, None, None]).reshape(self.n, 8, 3)).reshape(self.n, -1) / 10
        vel = wb(s.vel[:, None])[:, 0] / 10
        oo = self.course.obstacle_obs(s.pos, st)      # (N,M,4)
        on = torch.cat([st.cyl_on, st.box_on], 1).float()
        ctr = torch.cat([torch.cat([st.cyl_xy, st.cyl_h[..., None] / 2], -1), st.box_pos], 1)
        ext = torch.cat([torch.stack([st.cyl_r, st.cyl_r, st.cyl_h / 2], -1), st.box_half], 1)
        near = (wb(oo[..., :3]) / 5).clamp(-2, 2)
        clear = (oo[..., 3:4] / 5).clamp(-2, 2)
        cen = wb(ctr - s.pos[:, None]) / 10
        obst = (torch.cat([near, clear, cen, ext], -1) * on[..., None]).reshape(self.n, -1)
        w_nom = s.params.w_max
        phase = (2 - (self.goal - ng)).clamp(min=0)   # 0: more gates after the next one, 1: the next is the last, 2: all passed
        pos, Ro, wind, clock = s.pos, R, s.wind, self.steps / self.cfg.max_steps
        if self.long:                                 # a frame fixed to the current leg instead of the world
            org, th = self.course.frame(ng)
            c_, s_ = th.cos(), th.sin()
            z, o = torch.zeros_like(th), torch.ones_like(th)
            W = torch.stack([c_, s_, z, -s_, c_, z, z, z, o], -1).view(-1, 3, 3)
            turn = lambda v: torch.matmul(W, v[..., None])[..., 0]
            pos = turn(torch.cat([s.pos[:, :2] - org, s.pos[:, 2:]], 1))
            Ro, wind = torch.matmul(W, R), turn(s.wind)
            clock = (self.goal - ng) / 10             # the critic needs the gates still to come, not the time
        obs = torch.cat([
            pos / 10, vel, Ro.reshape(self.n, 9), s.omega / 10, s.motor / w_nom,
            self.hist.reshape(self.n, -1), corners,
            (phase[:, None] == torch.arange(3, device=phase.device)).float(), obst, on], 1)   # one_hot without its range check (a sync)
        self.raw_from = obs.shape[1] - 3 - obst.shape[1] - on.shape[1]   # one-hot and obstacle features: already scaled
        if self.cfg.route_obs > 0:                    # last, so every column before keeps its place
            obs = torch.cat([obs, (wb(self.route_ahead() - s.pos[:, None]) / 10).reshape(self.n, -1)], 1)
        priv = torch.cat([obs, wind / 5, clock[:, None],
                          self.since_g2[:, None] / self.cfg.finish_steps, self.level[:, None]], 1)
        if self.cfg.priv_obst_vel:                    # after everything else, so the critic graft is zero columns at the end
            pad3 = lambda x: x if x.shape[-1] == 3 else torch.cat([x, torch.zeros_like(x[..., :1])], -1)   # bobbing boxes: 3D already
            v3 = torch.cat([pad3(getattr(st, "cyl_v", torch.zeros_like(st.cyl_xy))), pad3(getattr(st, "box_v", torch.zeros_like(st.box_pos[..., :2])))], 1)
            priv = torch.cat([priv, (wb(v3) * on[..., None]).reshape(self.n, -1)], 1)
        if self.cfg.priv_leg_time:                    # critic only, last column (graft: one zero column)
            priv = torch.cat([priv, self.leg_steps[:, None].float() * self.cfg.dt], 1)
        if self.cfg.priv_gate_vel:                    # critic only, after priv_leg_time (graft: zero columns at the end)
            gv = getattr(self.course, "gate_vel", None)
            if gv is None:
                gv2 = torch.zeros(self.n, 2, 3, device=self.device)
            else:
                gi = torch.minimum(torch.stack([ng, ng + 1], 1), self.goal[:, None] - 1).clamp(max=gv.shape[1] - 1)
                gv2 = torch.gather(gv, 1, gi[..., None].expand(-1, -1, 3)) * (torch.stack([ng, ng + 1], 1) < self.goal[:, None])[..., None]
            priv = torch.cat([priv, wb(gv2).reshape(self.n, -1)], 1)
        if not self.cfg.obst_obs:
            k = self.raw_from + 3
            obs = torch.cat([obs[:, :k], torch.zeros_like(obs[:, k:k + obst.shape[1] + on.shape[1]]), obs[:, k + obst.shape[1] + on.shape[1]:]], 1)
        if self.cfg.actor_motion:                     # actor only, after everything else (graft: zero columns at the end)
            gv = getattr(self.course, "gate_vel", None)
            if gv is None:
                gv2 = torch.zeros(self.n, 2, 3, device=self.device)
            else:
                gi = torch.minimum(torch.stack([ng, ng + 1], 1), self.goal[:, None] - 1).clamp(max=gv.shape[1] - 1)
                gv2 = torch.gather(gv, 1, gi[..., None].expand(-1, -1, 3)) * (torch.stack([ng, ng + 1], 1) < self.goal[:, None])[..., None]
            pad3 = lambda x: x if x.shape[-1] == 3 else torch.cat([x, torch.zeros_like(x[..., :1])], -1)
            v3 = torch.cat([pad3(getattr(st, "cyl_v", torch.zeros_like(st.cyl_xy))), pad3(getattr(st, "box_v", torch.zeros_like(st.box_pos[..., :2])))], 1)
            ov = wb(v3) * on[..., None] * (1.0 if self.cfg.obst_obs else 0.0)
            obs = torch.cat([obs, (torch.cat([wb(gv2), ov], 1) / 5).clamp(-2, 2).reshape(self.n, -1)], 1)
        if self.cfg.safety:                           # the knob: last column of both (graft: one zero column each)
            kn = safety_feature(self.safety[:, None], self.cfg)
            obs = torch.cat([obs, kn], 1)
            priv = torch.cat([priv, kn], 1)
        return obs, priv

    def step(self, action):
        c, s = self.cfg, self.sim
        a = action.clamp(-1, 1)
        prev, prev_speed = s.pos, s.vel.norm(dim=1)
        if c.push_prob > 0:
            hit = self._rand(self.n) < c.push_prob * self.level
            r = torch.randn(self.n, 6, device=self.device, generator=self.gen)
            s.push(hit, r[:, :3] * c.push_dv * 0.6, r[:, 3:] * c.push_dw * 0.6)
        s.step(a)
        moving = self.long and self.course.moving
        kw = dict(t0=self.steps * c.dt, dt=c.dt) if moving else {}
        out = self.course.check(s.last_path, self.next_gate, **kw)
        rew, done, timeout, info, fail = self._outcome(a, prev, prev_speed, out, moving)
        if self.auto_reset:
            self.ticks += 1
            if self.long and self.course.bank is not None and self.ticks % c.bank_steps == 0:
                self.renew_bank()
            self.reset_mask(done, fail)
        if c.route_replan > 0:
            self._replan()
        obs, priv = self.observe()
        return obs, priv, rew, done, timeout, info

    def _outcome(self, a, prev, prev_speed, out, moving):
        """The part of step() after the physics and the course check: gate progress, termination, reward, statistics.
        Pure tensor code, so DRONERL_COMPILE=1 can torch.compile it (metal.compiled); returns rew, done, timeout, info, fail."""
        c, s = self.cfg, self.sim
        passed, missed, crashed = out["passed"], out["missed"], out["crashed"]
        if self.gate_steps:                        # per-gate time limit (crossover courses): no gate for too long is a miss
            self.since_gate = torch.where(passed, 0, self.since_gate + 1)
            slow = (self.since_gate >= self.gate_steps) & (self.next_gate < self.goal) & ~crashed & ~missed & ~passed
            missed = missed | slow
            out = dict(out, missed=missed, reason=torch.where(slow, 6, out["reason"]))
        tpos, _ = self._targets()
        tgt = torch.gather(tpos, 1, self.next_gate[:, None, None].expand(-1, 1, 3))[:, 0]
        if c.loop_shape and getattr(self.course, "loops", False):
            tgt = self._loop_target(tgt)
        if c.pl3_shape and getattr(self.course, "pl3", False):
            tgt = self._pl3_target(tgt)
        if c.dive_shape and getattr(self.course, "dive", False):
            tgt = self._dive_target(tgt)
        d1 = (tgt - s.pos)
        dist = d1.norm(dim=1)
        progress = (tgt - prev).norm(dim=1) - dist
        self.steps = self.steps + 1
        if moving:
            self.course.advance(self.steps * c.dt)
        recovering = self.next_gate == self.goal   # no progress reward past the last gate, only braking
        speed = s.vel.norm(dim=1)
        progress = torch.where(recovering, c.k_brake * (prev_speed - speed), c.k_progress * progress)
        if c.k_hg_align > 0 and getattr(self.course, "dive", False):     # vertical passes through horizontal gates
            from .course import gate_axes
            from .track import hgates
            st_ = self.course.state
            gk = torch.minimum(self.next_gate, self.goal - 1)[:, None]
            xg = gate_axes(*(q.gather(1, gk)[:, 0] for q in (st_.gate_yaw, st_.gate_pitch, st_.gate_roll)))[0]
            cosp = ((s.vel * xg).sum(1) / speed.clamp(min=0.1)).clamp(min=0)
            align = c.k_hg_align * cosp * (passed & hgates(st_).gather(1, gk)[:, 0]).float()
        else:
            align = None
        hg_now = None                              # the gate now ahead is horizontal (before the pass bookkeeping below)
        if (c.k_hg_speed > 0 or c.hg_flat_fast) and getattr(self.course, "dive", False):
            from .track import hgates
            gk2 = torch.minimum(self.next_gate, self.goal - 1)[:, None]
            hg_now = hgates(self.course.state).gather(1, gk2)[:, 0] & (self.next_gate < self.goal)
            gpos = self.course.state.gate_pos.gather(1, gk2[..., None].expand(-1, 1, 3))[:, 0]
            dg = (s.pos - gpos).norm(dim=1)
            near = dg < c.hg_brake_dist
            hg_pen = c.k_hg_speed * torch.relu(speed - (c.hg_vcap + c.hg_vramp * dg)) * (hg_now & near & ~passed).float()
        done2 = passed & (self.next_gate == self.goal - 1)
        self.lap = torch.where(done2, self.steps * c.dt, self.lap)
        self.next_gate = self.next_gate + passed.long()
        self.since_g2 = self.since_g2 + (self.next_gate == self.goal).long()
        fail = crashed | missed
        xt = torch.zeros_like(progress)
        if c.k_xt > 0:                             # distance from the reference route of the leg now being flown
            from .refpath import polyline_dist
            leg = torch.minimum(self.next_gate, self.goal - 1)
            ref = self.course.ref[torch.arange(self.n, device=self.device), leg]
            xt = torch.relu(polyline_dist(s.pos[:, :2], ref) - c.xt_free) * (self.next_gate < self.goal).float()
            if c.xt_moving_off and moving:
                xt = torch.where(self.course.leg_moving(torch.arange(self.n, device=self.device), leg), 0.0, xt)
        success = (self.since_g2 >= c.finish_steps) & (speed < c.finish_speed) & (s.pos[:, 2] > c.finish_alt) & ~fail
        limit = self.goal * c.steps_per_gate + 500 if self.long else c.max_steps
        timeout = (self.steps >= limit) & ~fail & ~success
        R = quat_to_mat(s.quat)
        axis = torch.matmul(R, self.cam_axis)
        cosv = (axis * d1).sum(1) / dist.clamp(min=0.3)
        off_axis = (1 - cosv / self.cos_free).clamp(0, 1.5) * (self.next_gate < self.goal).float()
        if getattr(self.course, "loops", False):   # on a power loop the gate is out of view and the route is a point: no view or
            from .track import loop_legs           # cross-track cost on that leg
            on_loop = loop_legs(self.course.state).gather(1, torch.minimum(self.next_gate, self.goal - 1)[:, None])[:, 0]
            off_axis = torch.where(on_loop, 0.0, off_axis)
            xt = torch.where(on_loop, 0.0, xt)
        if getattr(self.course, "pl3", False):     # likewise inside a three-gate power loop
            from .track import pl3_legs
            on_el = pl3_legs(self.course.state).gather(1, torch.minimum(self.next_gate, self.goal - 1)[:, None])[:, 0]
            off_axis = torch.where(on_el, 0.0, off_axis)
            xt = torch.where(on_el, 0.0, xt)
        if getattr(self.course, "dive", False):    # and inside a dive (the flat gates lie under the camera)
            from .track import dive_legs
            on_dv = dive_legs(self.course.state).gather(1, torch.minimum(self.next_gate, self.goal - 1)[:, None])[:, 0]
            if c.k_view_dive > 0:                  # look ahead at the dive's exit gate (one dive per course: the last dive gate)
                from .track import dive_gates
                dg = dive_gates(self.course.state)
                G = dg.shape[1]
                exit_col = (G - 1 - torch.flip(dg.long(), [1]).argmax(1)).clamp(max=G - 1)
                ex = torch.gather(tpos, 1, exit_col[:, None, None].expand(-1, 1, 3))[:, 0] - s.pos
                cosx = (axis * ex).sum(1) / ex.norm(dim=1).clamp(min=0.3)
                off_dive = (1 - cosx / self.cos_free).clamp(0, 1.5)
                view_dive = torch.where(on_dv & (self.next_gate < self.goal), off_dive, 0.0)
            off_axis = torch.where(on_dv, 0.0, off_axis)
            xt = torch.where(on_dv, 0.0, xt)
        if c.safety:                               # safety knob: per-env multipliers (SF_KEYS order); all 1 at s = 0.5
            sm = self.sf_mult
            rew = (progress + c.r_gate * passed.float() + c.r_finish * success.float()
                   - c.r_time * sm[:, 1] - c.r_crash * self.crash_scale * fail.float() * sm[:, 0]
                   - c.k_smooth * self.crash_scale * (a - self.hist[:, 0]).square().sum(1) * sm[:, 2]
                   - c.k_rate * s.omega.square().sum(1) * sm[:, 3] - c.k_view * off_axis - c.k_xt * xt)
        else:
            rew = (progress + c.r_gate * passed.float() + c.r_finish * success.float()
                   - c.r_time - c.r_crash * self.crash_scale * fail.float()
                   - c.k_smooth * self.crash_scale * (a - self.hist[:, 0]).square().sum(1)
                   - c.k_rate * s.omega.square().sum(1) - c.k_view * off_axis - c.k_xt * xt)
        if c.k_view_dive > 0 and getattr(self.course, "dive", False):
            rew = rew - c.k_view_dive * view_dive
        if align is not None:
            rew = rew + align
        self.leg_steps = self.leg_steps + 1
        if c.r_gate_fast > 0:                      # time-decaying gate bonus
            decay = torch.exp(-self.leg_steps.float() * c.dt / c.gate_tau)
            if c.hg_flat_fast and hg_now is not None:
                decay = torch.where(hg_now, 1.0, decay)
            rew = rew + c.r_gate_fast * passed.float() * decay
        if c.k_hg_speed > 0 and hg_now is not None:
            rew = rew - hg_pen
        if c.k_fast > 0:                           # speed-weighted progress (not on the recovery after the last gate)
            raw = (tgt - prev).norm(dim=1) - dist
            rew = rew + c.k_fast * raw * speed.clamp(max=c.fast_vcap) / c.fast_vref * (~recovering).float()
        if c.safety and c.sf_fast > 0:             # safety knob, s < 0.5: speed-weighted progress
            raw = (tgt - prev).norm(dim=1) - dist
            rew = rew + c.sf_fast * torch.relu(1 - 2 * self.safety) * raw * speed.clamp(max=c.fast_vcap) / c.fast_vref * (~recovering).float()
        if c.safety and c.sf_slow > 0:             # safety knob, s > 0.5: speed above sf_vsafe costs
            rew = rew - c.sf_slow * torch.relu(2 * self.safety - 1) * torch.relu(speed - c.sf_vsafe)
        self.leg_steps = torch.where(passed, 0, self.leg_steps)
        if c.r_lap_fast > 0:                       # success bonus that grows with lap speed (per gate)
            spg = self.lap / self.goal.clamp(min=1).float()
            full_run = (self.gate0 == 0).float()   # only flights from the real start (a mid-leg start would look fast)
            rew = rew + c.r_lap_fast * success.float() * full_run * self.goal.float() * torch.relu(1 - spg / c.lap_ref)
        if c.k_near > 0:                           # near-miss cost
            self.near_c = self._clearance(s.pos)
            if c.safety:
                nc = c.near_clear * self.sf_mult[:, 5]
                rew = rew - c.k_near * self.sf_mult[:, 4] * torch.relu(nc - self.near_c) / nc * (~fail).float()
            else:
                rew = rew - c.k_near * torch.relu(c.near_clear - self.near_c) / c.near_clear * (~fail).float()
        if (c.k_invert_dive > 0 or c.k_spin_dive > 0 or c.k_osc_dive > 0) and getattr(self.course, "dive", False):
            inv, spin, osc = self._dive_attitude(R, tpos)
            self.dive_terms = (c.k_invert_dive * inv, c.k_spin_dive * spin, c.k_osc_dive * osc)   # for reward checks
            rew = rew + c.k_invert_dive * inv - c.k_spin_dive * spin - c.k_osc_dive * osc
        rew = torch.where(torch.isfinite(rew), rew, torch.full_like(rew, -c.r_crash))   # a diverged state counts as a crash
        self.hist = torch.cat([a[:, None], self.hist[:, :-1]], 1)
        self.ret = self.ret + rew
        self.top_speed = torch.maximum(self.top_speed, s.vel.norm(dim=1))
        done = fail | success | timeout
        f = (done & ~self.from_demo).float()         # flights that began in a recorded state are counted apart
        hard = f * (self.level >= self.max_difficulty - 1e-4) * ~self.retry    # the curriculum is judged on its hardest level only
        self.stats = self.stats + torch.stack([
            f.sum(), (f * success).sum(), (f * (self.next_gate >= 1)).sum(), (f * (self.next_gate >= self.goal)).sum(),
            (f * crashed).sum(), (f * (missed & ~crashed)).sum(), (f * timeout).sum(),
            (f * success * self.lap).sum(), (f * self.ret).sum(), (f * self.steps).sum(), (f * self.top_speed).sum(),
            hard.sum(), (hard * success).sum(), (f * self.next_gate).sum(), (f * self.goal).sum(),
            (done & self.from_demo).float().sum(), (success & self.from_demo).float().sum()])
        info = dict(success=success, crashed=crashed, missed=missed & ~crashed, timeout=timeout, passed=passed,
                    lap=self.lap, gates=self.next_gate, goal=self.goal, reason=out["reason"], steps=self.steps, top_speed=self.top_speed)
        return rew, done, timeout, info, fail

    def _clearance(self, pos):
        """(N,) smallest clearance (m, from the surface to the drone sphere) to the observation window's obstacles and to the frames
        of the next gate and the last passed one (square frame: opening 2 gate_half, border gate_border, depth gate_depth; outside the
        frame's outer square the in-plane distance is the L-infinity one, a slight underestimate at the corners)."""
        cc = self.course.cfg
        st = self.course.window(self.next_gate, pos) if isinstance(self.course, Track) else self.course.window(self.next_gate)
        ob = self.course.obstacle_obs(pos, st)[..., 3].amin(1)
        full = self.course.state
        G = full.gate_yaw.shape[1]
        best = ob
        for gi in (torch.minimum(self.next_gate, self.goal - 1), (self.next_gate - 1).clamp(min=0)):
            gi = gi.clamp(max=G - 1)
            gp = full.gate_pos.gather(1, gi[:, None, None].expand(-1, 1, 3))[:, 0]
            gy = full.gate_yaw.gather(1, gi[:, None])[:, 0]
            d = pos - gp
            if getattr(full, "gate_pitch", None) is not None:
                gpt, grl = full.gate_pitch.gather(1, gi[:, None])[:, 0], full.gate_roll.gather(1, gi[:, None])[:, 0]
                X, Y, Z = to_gate(d[:, 0], d[:, 1], d[:, 2], gy.cos(), gy.sin(), gpt.cos(), gpt.sin(), grl.cos(), grl.sin())
            else:
                X, Y, Z = to_gate(d[:, 0], d[:, 1], d[:, 2], gy.cos(), gy.sin())
            m = torch.maximum(Y.abs(), Z.abs())
            dp = torch.relu(cc.gate_half - m) + torch.relu(m - cc.gate_half - cc.gate_border)
            dx = torch.relu(X.abs() - cc.gate_depth / 2)
            best = torch.minimum(best, torch.sqrt(dx * dx + dp * dp))
        return best - cc.drone_radius

    def _replan(self):
        """Live route on moving courses (EnvCfg.route_replan): this step re-plans the envs i with i = tick mod route_replan."""
        k = self._replan_tick % self.cfg.route_replan
        self._replan_tick += 1
        if k >= self.n or not (self.long and self.course.moving and getattr(self.course, "ref", None) is not None):
            return
        rows = torch.arange(k, self.n, self.cfg.route_replan, device=self.device)
        g = self.goal.index_select(0, rows)
        leg = torch.minimum(self.next_gate.index_select(0, rows), g - 1)
        rows, legs = torch.cat((rows, rows)), torch.cat((leg, torch.minimum(leg + 1, g - 1)))
        k = math.ceil(self.cfg.route_replan_cap * len(rows))
        if k < len(rows):                          # a fixed number of legs, those with moving obstacles first (no sync)
            pick = self.course.leg_moving(rows, legs).float().topk(k).indices
            rows, legs = rows[pick], legs[pick]
        self.course.replan(rows, legs)

    def pop_stats(self):
        v = dict(zip(STAT_NAMES, self.stats.tolist()))
        self.stats = torch.zeros_like(self.stats)
        e, k = max(v["episodes"], 1), max(v["success"], 1)
        return dict(episodes=v["episodes"], success=v["success"] / e, gate1=v["gate1"] / e, gate2=v["gate2"] / e,
                    crash=v["crash"] / e, miss=v["miss"] / e, timeout=v["timeout"] / e, lap=v["lap_sum"] / k,
                    ret=v["ret_sum"] / e, ep_len=v["len_sum"] / e, top_speed=v["top_speed_sum"] / e,
                    hard_episodes=v["hard_episodes"], hard_success=v["hard_success"] / max(v["hard_episodes"], 1),
                    gates=v["passed_sum"] / e, gate_share=v["passed_sum"] / max(v["goal_sum"], 1),
                    # chance of getting through one more gate: gates passed / gates attempted (the recovery counts as part of the last)
                    per_gate=v["passed_sum"] / max(v["passed_sum"] + v["crash"] + v["miss"] + v["timeout"], 1),
                    demo_episodes=v["demo_episodes"], demo_success=v["demo_success"] / max(v["demo_episodes"], 1))
