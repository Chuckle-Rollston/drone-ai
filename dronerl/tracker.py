"""A classical route-tracking pilot: tracking of the obstacle-aware shortest route (refpath.py), a velocity loop that
gives a desired acceleration, thrust along the needed direction and body rates from the attitude error (geometric control).
It uses the true state, like the teacher. The drag compensation, the thrust mapping and the gentle yaw follow
dronerl/pilot.py of the tilted-gate branch (worktree agent-ae212113065ec7e23), which plans timed paths through gate centres
instead and ignores obstacles. After the last gate it brakes to a hover. It is a reference flyer and a source of demonstrations, not a racer.
Batched, no syncs. Needs a RaceEnv on a long track whose Track keeps the route (EnvCfg.route_obs > 0 or k_xt > 0)."""
import dataclasses

import torch

from .mathutils import quat_to_mat


@dataclasses.dataclass
class TrackerCfg:
    speed: float = 12.0          # m/s cruise along the route
    look_max: float = 10.0       # m of route looked at ahead
    k_turn: float = 0.8          # speed / (1 + k_turn * bend of the route over look_max, rad)
    kp: float = 16.0             # position and velocity gains, as pilot.py
    kd: float = 8.0
    acc_max: float = 25.0        # m/s^2
    k_att: tuple = (10.0, 10.0, 3.0)   # 1/s attitude error to body rate


class RouteTracker:
    def __init__(self, cfg: TrackerCfg | None = None):
        self.cfg = cfg or TrackerCfg()

    def ahead(self, env):
        """World points (N,P,3) every 0.5 m along the route ahead of the drone (env.route_ahead with a fine step)."""
        c = env.cfg
        env.cfg = dataclasses.replace(c, route_obs=int(self.cfg.look_max / 0.5), route_step=0.5)
        try:
            return env.route_ahead()
        finally:
            env.cfg = c

    def __call__(self, env, obs=None):
        c, s = self.cfg, env.sim
        g = s.params.gravity
        R = quat_to_mat(s.quat)
        v = s.vel
        pts = self.ahead(env)                                                       # 0.5, 1.0, ... m ahead
        lead = pts[:, 0]
        tan = pts[:, 2] - pts[:, 0]
        tan = tan / tan.norm(dim=1, keepdim=True).clamp(min=1e-3)
        far = pts[:, -1] - pts[:, 2]
        far = far / far.norm(dim=1, keepdim=True).clamp(min=1e-3)
        turn = torch.acos((tan * far).sum(1).clamp(-1, 1))                         # how much the route bends in the next ~10 m
        speed = c.speed / (1 + c.k_turn * turn)
        done = (env.next_gate >= env.goal)[:, None]
        vref = torch.where(done, torch.zeros_like(v), speed[:, None] * tan)
        pref = torch.where(done, torch.cat([s.pos[:, :2], s.pos[:, 2:].clamp(min=2.0)], 1), lead)
        a = c.kp * (pref - s.pos) + c.kd * (vref - v)
        a = a * (c.acc_max / a.norm(dim=1, keepdim=True).clamp(min=c.acc_max))
        d = pts[:, 4] - s.pos
        m = s.mass[:, 0]
        drag = (0.3 * v + 0.012 * v.norm(dim=1, keepdim=True) * v) / m[:, None]       # rough, as in pilot.py
        f = a + drag + torch.tensor([0.0, 0.0, g], device=a.device)
        f = torch.cat((f[:, :2], f[:, 2:].clamp(min=0.3 * g)), 1)
        zd = f / f.norm(dim=1, keepdim=True).clamp(min=1e-3)
        zb = R[:, :, 2]
        h = s.hover_action()
        t_min = 4 * s.params.kf * s.params.w_min ** 2
        thrust = ((m * (f * zb).sum(1) - t_min) * (h + 1) / (m * g - t_min) - 1).clamp(-1, 1)
        psi = torch.where(done[:, 0], torch.atan2(R[:, 1, 0], R[:, 0, 0]), torch.atan2(d[:, 1], d[:, 0]))
        xc = torch.stack([psi.cos(), psi.sin(), torch.zeros_like(psi)], 1)
        yd = torch.linalg.cross(zd, xc)
        yd = yd / yd.norm(dim=1, keepdim=True).clamp(min=1e-3)
        xd = torch.linalg.cross(yd, zd)
        Rd = torch.stack([xd, yd, zd], 2)
        E = 0.5 * (Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd)
        e = torch.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], 1)                    # vee
        w = -torch.tensor(c.k_att, device=e.device) * e
        rates = (w / torch.tensor(s.params.max_rate, device=e.device)).clamp(-1, 1)
        return torch.cat([thrust[:, None], rates], 1)
