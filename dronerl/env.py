"""Vectorised gate racing environment (state-based observations, auto-reset). The course is the two-gate one, or a long
track when course_cfg is a TrackCfg; both give observations of the same size and meaning."""
import dataclasses
from dataclasses import dataclass

import torch

from .course import Course, CourseCfg
from .mathutils import quat_from_euler, quat_to_mat
from .physics import QuadParams, QuadSim
from .track import Track, TrackCfg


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
    cam_uptilt_deg: float = 45.0   # the nose is far down at speed; 45 deg sees the gate most often
    view_free_deg: float = 40.0    # no view cost while the target is within this angle of the camera axis
    # disturbances at randomize = 1
    push_prob: float = 0.004       # per step
    push_dv: float = 1.5           # m/s
    push_dw: float = 3.0           # rad/s


STAT_NAMES = ["episodes", "success", "gate1", "gate2", "crash", "miss", "timeout", "lap_sum", "ret_sum", "len_sum", "top_speed_sum", "hard_episodes", "hard_success", "passed_sum", "goal_sum"]
HIST = 4  # previous actions in the observation, covers the actuation latency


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
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed + 2)
        self.auto_reset = auto_reset
        n, d = num_envs, self.device
        self.max_difficulty = 0.0      # curriculum, set by the trainer
        self.crash_scale = 1.0         # scales crash and smoothness costs, set by set_curriculum
        self.retry_prob = 0.0          # chance that a failed layout is flown again (training only)
        self.retry = torch.zeros(n, dtype=torch.bool, device=d)
        self.fixed_difficulty = None   # evaluation: every env at this level
        self.next_gate = torch.zeros(n, dtype=torch.long, device=d)
        self.goal = self.course.goal()
        self.steps = torch.zeros(n, dtype=torch.long, device=d)
        self.since_g2 = torch.zeros(n, dtype=torch.long, device=d)
        self.hist = torch.zeros(n, HIST, 4, device=d)
        self.level = torch.zeros(n, device=d)
        self.lap = torch.zeros(n, device=d)
        self.ret = torch.zeros(n, device=d)
        self.top_speed = torch.zeros(n, device=d)
        self.stats = torch.zeros(len(STAT_NAMES), device=d)
        g = self.course.cfg.gate_half
        self.corners = torch.tensor([[0, g, g], [0, -g, g], [0, -g, -g], [0, g, -g]], device=d)
        up = torch.deg2rad(torch.tensor(self.cfg.cam_uptilt_deg))
        self.cos_free = float(torch.cos(torch.deg2rad(torch.tensor(self.cfg.view_free_deg))))
        self.cam_axis = torch.tensor([torch.cos(up), 0.0, torch.sin(up)], device=d)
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
        self.course.reset(mask & ~again, self.level)
        st = self.course.state
        self.goal = self.course.goal()
        r = self._rand(n, 7) * 2 - 1
        amp = 0.3 + 0.7 * self.level
        pos0, vel0, yaw0 = st.start_pos, r[:, 3:6] * 0.5 * amp[:, None], st.start_yaw
        gate0 = torch.zeros_like(self.steps)
        if self.cfg.mid_start > 0 and self.long and self.auto_reset:
            pos0, vel0, yaw0, gate0 = self._mid_start(mask, pos0, vel0, yaw0)
        quat = quat_from_euler(r[:, 0] * 0.2 * amp, r[:, 1] * 0.2 * amp, yaw0 + r[:, 2] * 0.3 * amp)
        self.sim.reset(mask, pos0, vel0, quat, randomize=self.level)
        a0 = torch.zeros(n, 4, device=self.device)
        a0[:, 0] = self.sim.hover_action()
        self.hist = torch.where(mask[:, None, None], a0[:, None].expand(-1, HIST, -1), self.hist)
        zl = torch.zeros_like(self.steps)
        zf = torch.zeros_like(self.ret)
        self.next_gate = torch.where(mask, gate0, self.next_gate)
        self.steps = torch.where(mask, zl, self.steps)
        self.since_g2 = torch.where(mask, zl, self.since_g2)
        self.lap = torch.where(mask, zf, self.lap)
        self.ret = torch.where(mask, zf, self.ret)
        self.top_speed = torch.where(mask, zf, self.top_speed)

    def _mid_start(self, mask, pos0, vel0, yaw0):
        """Replace the start of a share of the resets by a point on the reference route of leg k >= 1, flying along it."""
        c, st, n = self.cfg, self.course.state, self.n
        u = self._rand(n, 5 if c.mid_lat > 0 else 4)
        ar = torch.arange(n, device=self.device)
        mid = (u[:, 0] < c.mid_start) & (self.goal >= 2)
        k = torch.minimum(1 + (u[:, 1] * (self.goal - 1).float()).long(), self.goal - 1)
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
        s, st = self.sim, self.course.window(self.next_gate)
        R = quat_to_mat(s.quat)                       # body -> world
        wb = lambda v: torch.matmul(v, R)             # (N,K,3) world vectors -> body (v^T R)
        tpos, tyaw = self._targets()
        ng = self.next_gate
        idx = torch.stack([ng, ng + 1], 1)
        c = torch.gather(tpos, 1, idx[..., None].expand(-1, -1, 3))
        y = torch.gather(tyaw, 1, idx)
        cy, sy = torch.cos(y)[..., None], torch.sin(y)[..., None]
        k = self.corners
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
            torch.nn.functional.one_hot(phase, 3).float(), obst, on], 1)
        self.raw_from = obs.shape[1] - 3 - obst.shape[1] - on.shape[1]   # one-hot and obstacle features: already scaled
        if self.cfg.route_obs > 0:                    # last, so every column before keeps its place
            obs = torch.cat([obs, (wb(self.route_ahead() - s.pos[:, None]) / 10).reshape(self.n, -1)], 1)
        priv = torch.cat([obs, wind / 5, clock[:, None],
                          self.since_g2[:, None] / self.cfg.finish_steps, self.level[:, None]], 1)
        if not self.cfg.obst_obs:
            k = self.raw_from + 3
            obs = torch.cat([obs[:, :k], torch.zeros_like(obs[:, k:k + obst.shape[1] + on.shape[1]]), obs[:, k + obst.shape[1] + on.shape[1]:]], 1)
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
        out = self.course.check(s.last_path, self.next_gate)
        passed, missed, crashed = out["passed"], out["missed"], out["crashed"]
        tpos, _ = self._targets()
        tgt = torch.gather(tpos, 1, self.next_gate[:, None, None].expand(-1, 1, 3))[:, 0]
        d1 = (tgt - s.pos)
        dist = d1.norm(dim=1)
        progress = (tgt - prev).norm(dim=1) - dist
        self.steps = self.steps + 1
        recovering = self.next_gate == self.goal   # no progress reward past the last gate, only braking
        speed = s.vel.norm(dim=1)
        progress = torch.where(recovering, c.k_brake * (prev_speed - speed), c.k_progress * progress)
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
        success = (self.since_g2 >= c.finish_steps) & (speed < c.finish_speed) & (s.pos[:, 2] > c.finish_alt) & ~fail
        limit = self.goal * c.steps_per_gate + 500 if self.long else c.max_steps
        timeout = (self.steps >= limit) & ~fail & ~success
        R = quat_to_mat(s.quat)
        axis = torch.matmul(R, self.cam_axis)
        cosv = (axis * d1).sum(1) / dist.clamp(min=0.3)
        off_axis = (1 - cosv / self.cos_free).clamp(0, 1.5) * (self.next_gate < self.goal).float()
        rew = (progress + c.r_gate * passed.float() + c.r_finish * success.float()
               - c.r_time - c.r_crash * self.crash_scale * fail.float()
               - c.k_smooth * self.crash_scale * (a - self.hist[:, 0]).square().sum(1)
               - c.k_rate * s.omega.square().sum(1) - c.k_view * off_axis - c.k_xt * xt)
        rew = torch.where(torch.isfinite(rew), rew, torch.full_like(rew, -c.r_crash))   # a diverged state counts as a crash
        self.hist = torch.cat([a[:, None], self.hist[:, :-1]], 1)
        self.ret = self.ret + rew
        self.top_speed = torch.maximum(self.top_speed, s.vel.norm(dim=1))
        done = fail | success | timeout
        f = done.float()
        hard = f * (self.level >= self.max_difficulty - 1e-4) * ~self.retry    # the curriculum is judged on its hardest level only
        self.stats = self.stats + torch.stack([
            f.sum(), success.float().sum(), (f * (self.next_gate >= 1)).sum(), (f * (self.next_gate >= self.goal)).sum(),
            crashed.float().sum(), (missed & ~crashed).float().sum(), timeout.float().sum(),
            (success.float() * self.lap).sum(), (f * self.ret).sum(), (f * self.steps).sum(), (f * self.top_speed).sum(),
            hard.sum(), (hard * success).sum(), (f * self.next_gate).sum(), (f * self.goal).sum()])
        info = dict(success=success, crashed=crashed, missed=missed & ~crashed, timeout=timeout, passed=passed,
                    lap=self.lap, gates=self.next_gate, goal=self.goal, reason=out["reason"], steps=self.steps, top_speed=self.top_speed)
        if self.auto_reset:
            self.ticks += 1
            if self.long and self.course.bank is not None and self.ticks % c.bank_steps == 0:
                self.renew_bank()
            self.reset_mask(done, fail)
        obs, priv = self.observe()
        return obs, priv, rew, done, timeout, info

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
                    per_gate=v["passed_sum"] / max(v["passed_sum"] + v["crash"] + v["miss"] + v["timeout"], 1))
