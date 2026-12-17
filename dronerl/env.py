"""Vectorised two-gate racing environment (state-based observations, auto-reset)."""
from dataclasses import dataclass

import torch

from .course import Course, CourseCfg
from .mathutils import quat_from_euler, quat_to_mat
from .physics import QuadParams, QuadSim


@dataclass
class EnvCfg:
    dt: float = 0.01
    max_steps: int = 1000          # 10 s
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
    cam_uptilt_deg: float = 45.0   # the nose is far down at speed; 45 deg sees the gate most often
    view_free_deg: float = 40.0    # no view cost while the target is within this angle of the camera axis
    # disturbances at randomize = 1
    push_prob: float = 0.004       # per step
    push_dv: float = 1.5           # m/s
    push_dw: float = 3.0           # rad/s


STAT_NAMES = ["episodes", "success", "gate1", "gate2", "crash", "miss", "timeout", "lap_sum", "ret_sum", "len_sum", "top_speed_sum", "hard_episodes", "hard_success"]
HIST = 4  # previous actions in the observation, covers the actuation latency


class RaceEnv:
    def __init__(self, num_envs, device="mps", cfg=None, course_cfg=None, params=None, seed=0, auto_reset=True):
        self.n, self.device = num_envs, torch.device(device)
        self.cfg = cfg or EnvCfg()
        self.sim = QuadSim(num_envs, device, params or QuadParams(), dt=self.cfg.dt, seed=seed)
        self.course = Course(num_envs, device, course_cfg or CourseCfg(), seed=seed + 1)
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

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.device, generator=self.gen)

    def reset_mask(self, mask, failed=None):
        n = self.n
        if self.fixed_difficulty is not None:
            lvl = torch.full((n,), float(self.fixed_difficulty), device=self.device)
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
        r = self._rand(n, 7) * 2 - 1
        amp = 0.3 + 0.7 * self.level
        quat = quat_from_euler(r[:, 0] * 0.2 * amp, r[:, 1] * 0.2 * amp, st.start_yaw + r[:, 2] * 0.3 * amp)
        self.sim.reset(mask, st.start_pos, r[:, 3:6] * 0.5 * amp[:, None], quat, randomize=self.level)
        a0 = torch.zeros(n, 4, device=self.device)
        a0[:, 0] = self.sim.hover_action()
        self.hist = torch.where(mask[:, None, None], a0[:, None].expand(-1, HIST, -1), self.hist)
        zl = torch.zeros_like(self.steps)
        zf = torch.zeros_like(self.ret)
        self.next_gate = torch.where(mask, zl, self.next_gate)
        self.steps = torch.where(mask, zl, self.steps)
        self.since_g2 = torch.where(mask, zl, self.since_g2)
        self.lap = torch.where(mask, zf, self.lap)
        self.ret = torch.where(mask, zf, self.ret)
        self.top_speed = torch.where(mask, zf, self.top_speed)

    def _targets(self):
        """Centres (N,4,3) and yaws (N,4): gate 1, gate 2 and two virtual points straight beyond gate 2."""
        st = self.course.state
        y2 = st.gate_yaw[:, 1]
        dirn = torch.stack([torch.cos(y2), torch.sin(y2), torch.zeros_like(y2)], -1)
        v1 = st.gate_pos[:, 1] + dirn * self.cfg.virtual_dist
        pos = torch.cat([st.gate_pos, v1[:, None], (v1 + dirn * 2)[:, None]], 1)
        return pos, torch.cat([st.gate_yaw, y2[:, None], y2[:, None]], 1)

    def observe(self):
        s, st = self.sim, self.course.state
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
        oo = self.course.obstacle_obs(s.pos)          # (N,M,4)
        on = torch.cat([st.cyl_on, st.box_on], 1).float()
        ctr = torch.cat([torch.cat([st.cyl_xy, st.cyl_h[..., None] / 2], -1), st.box_pos], 1)
        ext = torch.cat([torch.stack([st.cyl_r, st.cyl_r, st.cyl_h / 2], -1), st.box_half], 1)
        near = (wb(oo[..., :3]) / 5).clamp(-2, 2)
        clear = (oo[..., 3:4] / 5).clamp(-2, 2)
        cen = wb(ctr - s.pos[:, None]) / 10
        obst = (torch.cat([near, clear, cen, ext], -1) * on[..., None]).reshape(self.n, -1)
        w_nom = s.params.w_max
        obs = torch.cat([
            s.pos / 10, vel, R.reshape(self.n, 9), s.omega / 10, s.motor / w_nom,
            self.hist.reshape(self.n, -1), corners,
            torch.nn.functional.one_hot(ng, 3).float(), obst, on], 1)
        priv = torch.cat([obs, s.wind / 5, self.steps[:, None] / self.cfg.max_steps,
                          self.since_g2[:, None] / self.cfg.finish_steps, self.level[:, None]], 1)
        self.raw_from = obs.shape[1] - 3 - obst.shape[1] - on.shape[1]   # one-hot and obstacle features: already scaled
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
        recovering = self.next_gate == 2       # no progress reward past gate 2, only braking
        speed = s.vel.norm(dim=1)
        progress = torch.where(recovering, c.k_brake * (prev_speed - speed), c.k_progress * progress)
        done2 = passed & (self.next_gate == 1)
        self.lap = torch.where(done2, self.steps * c.dt, self.lap)
        self.next_gate = self.next_gate + passed.long()
        self.since_g2 = self.since_g2 + (self.next_gate == 2).long()
        fail = crashed | missed
        success = (self.since_g2 >= c.finish_steps) & (speed < c.finish_speed) & (s.pos[:, 2] > c.finish_alt) & ~fail
        timeout = (self.steps >= c.max_steps) & ~fail & ~success
        R = quat_to_mat(s.quat)
        axis = torch.matmul(R, self.cam_axis)
        cosv = (axis * d1).sum(1) / dist.clamp(min=0.3)
        off_axis = (1 - cosv / self.cos_free).clamp(0, 1.5) * (self.next_gate < 2).float()
        rew = (progress + c.r_gate * passed.float() + c.r_finish * success.float()
               - c.r_time - c.r_crash * self.crash_scale * fail.float()
               - c.k_smooth * self.crash_scale * (a - self.hist[:, 0]).square().sum(1)
               - c.k_rate * s.omega.square().sum(1) - c.k_view * off_axis)
        rew = torch.where(torch.isfinite(rew), rew, torch.full_like(rew, -c.r_crash))   # a diverged state counts as a crash
        self.hist = torch.cat([a[:, None], self.hist[:, :-1]], 1)
        self.ret = self.ret + rew
        self.top_speed = torch.maximum(self.top_speed, s.vel.norm(dim=1))
        done = fail | success | timeout
        f = done.float()
        hard = f * (self.level >= self.max_difficulty - 1e-4) * ~self.retry    # the curriculum is judged on its hardest level only
        self.stats = self.stats + torch.stack([
            f.sum(), success.float().sum(), (f * (self.next_gate >= 1)).sum(), (f * (self.next_gate >= 2)).sum(),
            crashed.float().sum(), (missed & ~crashed).float().sum(), timeout.float().sum(),
            (success.float() * self.lap).sum(), (f * self.ret).sum(), (f * self.steps).sum(), (f * self.top_speed).sum(),
            hard.sum(), (hard * success).sum()])
        info = dict(success=success, crashed=crashed, missed=missed & ~crashed, timeout=timeout, passed=passed,
                    lap=self.lap, reason=out["reason"], steps=self.steps, top_speed=self.top_speed)
        if self.auto_reset:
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
                    hard_episodes=v["hard_episodes"], hard_success=v["hard_success"] / max(v["hard_episodes"], 1))
