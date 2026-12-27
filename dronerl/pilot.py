"""Copied from the tilted-gate branch (worktree agent-ae212113065ec7e23, dronerl/pilot.py) and adapted to this branch:
no tilted gates or loops here, and RoutePilot below flies the obstacle-aware shortest route (refpath.py).

Scripted pilot: a smooth path through the gates, a speed profile within set acceleration limits, and a geometric tracking
controller that turns it into stick commands. No learning. It shows that a course can be flown within the drone's limits
(tilted gates in particular) and makes clips of such flights. policy(env, obs) interface as in policies.py; works with
dronerl.evaluate (reset() plans one path per env). Best at difficulty 0: it knows nothing of wind or randomised parameters,
and it ignores obstacles. A power loop (a gate listed twice, or the gate beside it next) is flown as a vertical circle of
radius loop_r over the gate; there the thrust may point down (inverted at the top) and the heading is held.

    pilot = Pilot(v_max=10)
    evaluate(pilot, 4, 0.0, "cpu", course_cfg=track_cfg("media/courses/chimney.json"))
    pilot.peak     # per env: largest thrust used (in g), speed and tracking error
"""
import math

import numpy as np
import torch

from .mathutils import quat_to_mat


def _catmull_rom(P, k=40):
    """Centripetal Catmull-Rom curve through the points P (M,3), k samples per segment, and the segment of each sample."""
    P = np.concatenate((2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]))
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5 + 1e-6
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5 + 1e-6
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5 + 1e-6
        t = np.linspace(t1, t2, k, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.concatenate(out + [P[-2:-1]]), np.minimum(np.arange(len(out) * k + 1) // k, len(out) - 1)


def plan(points, v_max, a_lat, a_lon, dt=0.01, ds=0.05, up_min=0.35, free=None):
    """Reference position, velocity and acceleration (T,3), heading (T,) and the free flag (T,) every dt along a smooth curve
    through points, from rest to rest. Speeds are lowered until the thrust vector a + g never points less than up_min g
    upwards: a quad cannot pull downwards, so a climb can only be stopped by gravity, i.e. at about 1 g. Not so on segments
    flagged free (len(points) - 1 flags), the loops: there it flies inverted and holds its heading."""
    c, seg = _catmull_rom(np.asarray(points, dtype=np.float64))
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))))
    s_new = np.arange(0.0, s[-1], ds)
    c = np.stack([np.interp(s_new, s, c[:, j]) for j in range(3)], 1)
    fr = np.zeros(len(c), bool) if free is None else np.asarray(free, bool)[seg[np.searchsorted(s, s_new, side="right") - 1]]
    d1, d2 = np.gradient(c, ds, axis=0), np.gradient(np.gradient(c, ds, axis=0), ds, axis=0)
    kappa = np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
    lim = np.minimum(v_max, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
    tang = d1 / np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-9)
    curv = d2 - (d2 * tang).sum(1, keepdims=True) * tang                       # curvature vector, kappa * normal
    for _ in range(200):
        v = lim.copy()
        v[0] = v[-1] = 0.0
        for i in range(1, len(v)):                                 # speed up and slow down within a_lon
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_lon * ds))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_lon * ds))
        acc = tang * (np.gradient(v * v / 2, ds))[:, None] + curv * (v * v)[:, None]
        bad = (acc[:, 2] + 9.81 < up_min * 9.81) & ~fr
        if not bad.any():
            break
        lim = np.where(np.convolve(bad, np.ones(41), "same") > 0, np.minimum(lim, v) * 0.93, lim)
    t = np.concatenate(([0.0], np.cumsum(2 * ds / np.maximum(v[1:] + v[:-1], 1e-3))))
    tt = np.arange(0.0, t[-1], dt)
    p = np.stack([np.interp(tt, t, c[:, j]) for j in range(3)], 1)
    vel = np.gradient(p, dt, axis=0)
    f = np.interp(tt, t, fr.astype(float)) > 0
    yaw, h, k = np.zeros(len(p)), math.atan2(c[-1, 1] - c[0, 1], c[-1, 0] - c[0, 0]), int(0.6 / dt)
    near = np.convolve(f, np.ones(2 * k + 1), "same") > 0
    for i in range(len(p)):                                        # where the path goes over the next ~1 s, held when that is straight up
        w = p[min(i + k, len(p) - 1)] - p[max(i - k, 0)]
        if math.hypot(w[0], w[1]) > 1.0 and not near[i]:
            h += math.remainder(math.atan2(w[1], w[0]) - h, 2 * math.pi)
        yaw[i] = h
    return p, vel, np.gradient(vel, dt, axis=0), yaw, f


class Pilot:
    def __init__(self, v_max=10.0, a_lat=20.0, a_lon=12.0, through=1.2, kp=16.0, kd=8.0, k_att=10.0, loop_r=1.8):
        self.v_max, self.a_lat, self.a_lon, self.through, self.loop_r = v_max, a_lat, a_lon, through, loop_r
        self.kp, self.kd, self.k_att = kp, kd, k_att

    def waypoints(self, env, i):
        """Start, then through each gate straight along its pass direction, then on and stop; a loop between a gate and the
        same (or the neighbouring) gate goes round a vertical circle, as low as the ceiling needs. Also the free flags."""
        st, cfg = env.course.state, env.course.cfg
        n = int(env.goal[i])
        y = st.gate_yaw[i, :n]
        x = torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), -1).cpu().numpy()
        c = st.gate_pos[i, :n].cpu().numpy()
        pts, free = [st.start_pos[i].cpu().numpy()], []                   # free[j]: the segment from pts[j] to pts[j + 1]
        add = lambda q, fl: (pts.append(q), free.append(fl))
        for k in range(n):
            loop = k and np.linalg.norm(c[k] - c[k - 1]) < getattr(cfg, "loop_dist", 0.0)
            if loop:
                r = min(self.loop_r, (cfg.bounds_hi[2] - cfg.drone_radius - 0.4 - c[k - 1][2]) / 2)
                for f in np.linspace(0.25, 0.75, 5):
                    add(c[k - 1] + (c[k] - c[k - 1]) * f + r * (np.sin(2 * np.pi * f) * x[k] + (1 - np.cos(2 * np.pi * f)) * np.array([0, 0, 1.0])), True)
            add(c[k] - self.through * x[k], bool(loop))
            add(c[k], False)
            add(c[k] + self.through * x[k], False)
        add(c[-1] + 5 * x[-1], False)
        return np.array(pts), free

    def reset(self, env):
        ref = []
        for i in range(env.n):
            pts, free = self.waypoints(env, i)
            ref.append(plan(pts, self.v_max, self.a_lat, self.a_lon, env.cfg.dt, free=free))
        T = max(len(r[0]) for r in ref)
        pad = lambda x, hold: np.concatenate((x, np.repeat(x[-1:] * hold, T - len(x), 0)))
        self.ref = [torch.tensor(np.stack([pad(r[j], j in (0, 3)) for r in ref]), dtype=torch.float32, device=env.device) for j in range(5)]
        self.peak = torch.zeros(env.n, 3, device=env.device)        # thrust (g), speed, tracking error

    def __call__(self, env, obs):
        s, g = env.sim, 9.81
        i = env.steps.clamp(max=self.ref[0].shape[1] - 1)
        p, v, a, yaw, free = (r[torch.arange(env.n, device=env.device), i] for r in self.ref)
        m = s.mass[:, 0]
        # desired acceleration, rough drag compensation, thrust vector
        drag = (0.3 * s.vel + 0.012 * s.vel.norm(dim=1, keepdim=True) * s.vel) / m[:, None]
        f = a + self.kp * (p - s.pos) + self.kd * (v - s.vel) + drag + torch.tensor([0.0, 0.0, g], device=env.device)
        # never ask for thrust that points down (it flips the drone), except in a loop
        f = torch.cat((f[:, :2], torch.where(free[:, None] > 0, f[:, 2:], f[:, 2:].clamp(min=0.3 * g))), 1)
        R = quat_to_mat(s.quat)
        b3d = f / f.norm(dim=1, keepdim=True).clamp(min=1e-6)
        # desired attitude from the lateral axis, which stays clear of the thrust in a loop over the nose
        b2c = torch.stack((-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)), 1)
        b1d = torch.linalg.cross(b2c, b3d)
        b1d = b1d / b1d.norm(dim=1, keepdim=True).clamp(min=1e-6)
        Rd = torch.stack((b1d, torch.linalg.cross(b3d, b1d), b3d), 2)
        E = 0.5 * (Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd)                  # attitude error, body frame
        rate = -self.k_att * torch.stack((E[:, 2, 1], E[:, 0, 2], 0.3 * E[:, 1, 0]), 1)     # yaw has little authority: gently
        thrust = m * (f * R[:, :, 2]).sum(1)
        # thrust is linear in the action: idle near 4 kf w_min^2, hover at hover_action()
        a_h = s.hover_action()
        t_min = 4 * s.params.kf * s.params.w_min ** 2
        act_t = (thrust - t_min) * (a_h + 1) / (m * g - t_min) - 1
        max_rate = torch.tensor(s.params.max_rate, device=env.device)
        t_max = t_min + 2 * (m * g - t_min) / (a_h + 1)
        self.peak = torch.maximum(self.peak, torch.stack((thrust.clamp(max=t_max) / (m * g), s.vel.norm(dim=1), (p - s.pos).norm(dim=1)), 1))
        return torch.cat((act_t[:, None], rate / max_rate), 1).clamp(-1, 1)


class RoutePilot(Pilot):
    """Pilot through the corners of the obstacle-aware shortest route between the gates (Track.ref, so the env needs
    route_obs or k_xt), each gate still entered and left straight along its axis."""

    def waypoints(self, env, i):
        st = env.course.state
        n = int(env.goal[i])
        ref = env.course.ref[i].cpu().numpy()                                   # (G,K,2)
        c = st.gate_pos[i, :n].cpu().numpy()
        y = st.gate_yaw[i, :n].cpu().numpy()
        x = np.stack((np.cos(y), np.sin(y), np.zeros_like(y)), -1)
        z0 = float(st.start_pos[i, 2])
        pts = [st.start_pos[i].cpu().numpy()]
        for k in range(n):
            za = z0 if k == 0 else c[k - 1][2]
            q = ref[k]
            keep = np.concatenate(([True], np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-4))
            q = q[keep][1:-1]                                                   # inner corners only
            L = np.linalg.norm(c[k][:2] - pts[-1][:2]) + 1e-6
            for v in q:
                f = np.clip(np.linalg.norm(v - pts[-1][:2]) / L, 0, 1)
                if np.linalg.norm(v - (c[k][:2] - self.through * x[k][:2])) > 1.0 and (k == 0 or np.linalg.norm(v - (c[k - 1][:2] + self.through * x[k - 1][:2])) > 1.0):
                    pts.append(np.array([v[0], v[1], za + (c[k][2] - za) * f]))
            pts += [c[k] - self.through * x[k], c[k], c[k] + self.through * x[k]]
        pts.append(c[-1] + 5 * x[-1])
        return np.array(pts), [False] * (len(pts) - 1)


class DivePilot(Pilot):
    """Pilot for courses with dives (TrackCfg.dive_share) or other non-upright gates: every gate is entered and left straight along
    its 3D pass direction (course.gate_axes), by `through` metres or 0.45 of the distance to the gate before / after it, whichever is
    less, so the stacked flat gates of a dive (0.6-2 m apart) are flown straight down one after the other and the two 90 degree
    joints become tight turns round the touching frames."""

    def waypoints(self, env, i):
        from .course import gate_axes
        st = env.course.state
        n = int(env.goal[i])
        x = gate_axes(st.gate_yaw[i, :n], st.gate_pitch[i, :n], st.gate_roll[i, :n])[0].cpu().numpy()
        c = st.gate_pos[i, :n].cpu().numpy()
        pts = [st.start_pos[i].cpu().numpy()]
        for k in range(n):
            d0 = np.linalg.norm(c[k] - (c[k - 1] if k else pts[0]))
            d1 = np.linalg.norm(c[k + 1] - c[k]) if k + 1 < n else 1e9
            t = min(self.through, 0.45 * d0, 0.45 * d1)
            pts += [c[k] - t * x[k], c[k], c[k] + t * x[k]]
        pts.append(c[-1] + 5 * x[-1])
        return np.array(pts), [False] * (len(pts) - 1)
