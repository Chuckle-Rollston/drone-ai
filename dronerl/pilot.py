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


def plan(points, v_max, a_lat, a_lon, dt=0.01, ds=0.05, up_min=0.35, free=None, v_start=0.0):
    """Reference position, velocity and acceleration (T,3), heading (T,) and the free flag (T,) every dt along a smooth curve
    through points, from v_start (0: rest; capped by the first point's curvature limit) to rest. Speeds are lowered until the thrust vector a + g never points less than up_min g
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
        v[0], v[-1] = min(v_start, lim[0]), 0.0
        # speed up and slow down within a_lon: w = v^2 obeys w[i] = min(w[i], w[i-1] + c) forwards (and backwards), i.e.
        # w[i] = c i + min_{j <= i} (w[j] - c j): a running minimum (same result as the step-by-step loop, without the Python loop)
        c2, idx = 2 * a_lon * ds, np.arange(len(v))
        w = v * v
        w = np.minimum(w, c2 * idx + np.minimum.accumulate(w - c2 * idx))
        r = w[::-1]
        r = np.minimum(r, c2 * idx + np.minimum.accumulate(r - c2 * idx))
        v = np.sqrt(r[::-1])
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

    def _index(self, env):
        """Reference sample each env tracks now: the plan's clock (subclasses: the nearest point)."""
        return env.steps.clamp(max=self.ref[0].shape[1] - 1)

    def __call__(self, env, obs):
        s, g = env.sim, 9.81
        i = self._index(env)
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


class HGatePilot(Pilot):
    """Scripted horizontal-gate pilot (25 Dec 2026): flies the obstacle-aware route between gates like RoutePilot (Track.ref, so the env
    needs k_xt, route_obs or mid_start), but a horizontal gate (track.hgates) is flown as the generator built it (coursegen.add_hgate,
    hgate_geometry): level at the approach height to the turn start r before the gate (r = its rise), a quarter circle of radius r into
    the vertical pass, a quarter circle out to the exit level r beyond it, then on to the next gate. A quad cannot pull downwards, so the
    arc that curves over the top (a climb's exit, a dive's entry) is flown "free" (thrust may point down, heading held), like a loop.
    The speed profile (plan) keeps the thrust within a_lat / a_lon and v_max.

    segment=True plans only from the drone's current state (position and speed at reset, e.g. EnvCfg.hg_start warm-up starts) through
    the next gate (if horizontal, its exit and the gate after it), then 5 m on: the piece a behaviour-cloning teacher or a demo start
    needs. arc_pts samples per quarter circle."""

    def __init__(self, v_max=14.0, a_lat=25.0, a_lon=15.0, through=1.2, segment=False, arc_pts=6, **kw):
        super().__init__(v_max=v_max, a_lat=a_lat, a_lon=a_lon, through=through, **kw)
        self.segment, self.arc_pts = segment, arc_pts
        self.env_overrides = {"k_xt": 0.05}                    # makes the env build its reference routes (reward only)

    @staticmethod
    def arcs(G, yaw, sgn, r, n=6):
        """Points of the two quarter circles through a horizontal gate at G (3,), heading yaw, climbing (sgn 1) or diving (-1), radius r:
        entry from the turn start a = G - r f - sgn r z (centre G - r f) to G, exit from G to b = G + r f + sgn r z (centre G + r f).
        Returns entry (n,3) without G, exit (n,3) without G, f."""
        f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        z = np.array([0.0, 0.0, 1.0])
        th = np.linspace(0.0, math.pi / 2, n + 1)[:-1]
        entry = (G - r * f)[None] + (r * np.sin(th))[:, None] * f - (sgn * r * np.cos(th))[:, None] * z     # angle from the bottom/top
        ph = np.linspace(0.0, math.pi / 2, n + 1)[1:]
        exit_ = (G + r * f)[None] - (r * np.cos(ph))[:, None] * f + (sgn * r * np.sin(ph))[:, None] * z
        return entry, exit_, f

    def waypoints(self, env, i):
        from .coursegen import hgate_geometry
        from .track import hgates
        st = env.course.state
        n = int(env.goal[i])
        hg = hgates(st)[i, :n].cpu().numpy()
        rise = hgate_geometry(st)["rise"][i, :n].cpu().numpy()
        ref = env.course.ref[i].cpu().numpy() if getattr(env.course, "ref", None) is not None else None
        c = self._centres(env, i, n)
        y = st.gate_yaw[i, :n].cpu().numpy()
        pitch = st.gate_pitch[i, :n].cpu().numpy()
        x = np.stack((np.cos(y), np.sin(y), np.zeros_like(y)), -1)
        if self.segment:
            k0 = int(env.next_gate[i])
            k1 = min(n - 1, k0 + (2 if hg[k0] else 1))
            pts = [env.sim.pos[i].cpu().numpy().astype(np.float64)]
        else:
            k0, k1 = 0, n - 1
            pts = [st.start_pos[i].cpu().numpy().astype(np.float64)]
        free = []
        add = lambda q, fl=False: (pts.append(np.asarray(q, np.float64)), free.append(fl))
        for k in range(k0, k1 + 1):
            if hg[k]:
                sgn = 1.0 if pitch[k] > 0 else -1.0
                entry, exit_, f = self.arcs(c[k], float(y[k]), sgn, float(rise[k]), self.arc_pts)
                a = entry[0]
                self._corners(ref, k, pts, add, a[:2], a[2], x, c, k == k0)
                for q in entry:
                    add(q, sgn < 0)                 # a dive's entry curves over the top: free
                add(c[k], sgn < 0)
                for q in exit_:
                    add(q, sgn > 0)                 # a climb's exit curves over the top: free
            else:
                self._corners(ref, k, pts, add, (c[k] - self.through * x[k])[:2], None, x, c, k == k0)
                add(c[k] - self.through * x[k])
                add(c[k])
                add(c[k] + self.through * x[k])
        last = pts[-1] - pts[-2]
        add(pts[-1] + 5 * last / max(np.linalg.norm(last), 1e-6))
        return np.array(pts), free

    def _centres(self, env, i, n):
        """Gate centres the route is planned through (MGateOraclePilot: where sliding gates will be when the drone gets there)."""
        return env.course.state.gate_pos[i, :n].cpu().numpy()

    def _corners(self, ref, k, pts, add, target_xy, z_end, x, c, first):
        """Inner corners of leg k's reference route between the last point and target_xy (heights interpolated to z_end, default the
        gate's), skipping corners within 1 m of either end."""
        if ref is None:
            return
        q = ref[k]
        keep = np.concatenate(([True], np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-4))
        q = q[keep][1:-1]
        p0 = pts[-1]
        z1 = c[k][2] if z_end is None else z_end
        L = np.linalg.norm(target_xy - p0[:2]) + 1e-6
        # only corners ahead of the drone (between it and the target, in plan)
        d = target_xy - p0[:2]
        for v in q:
            t = float(np.dot(v - p0[:2], d) / (L * L))
            if 0.0 < t < 1.0 and np.linalg.norm(v - target_xy) > 1.0 and np.linalg.norm(v - p0[:2]) > 1.0:
                add(np.array([v[0], v[1], p0[2] + (z1 - p0[2]) * t]))

    def reset(self, env):
        ref = []
        for i in range(env.n):
            pts, free = self.waypoints(env, i)
            v0 = float(env.sim.vel[i].norm()) if self.segment else 0.0
            ref.append(plan(pts, self.v_max, self.a_lat, self.a_lon, env.cfg.dt, free=free, v_start=v0))
        T = max(len(r[0]) for r in ref)
        pad = lambda x, hold: np.concatenate((x, np.repeat(x[-1:] * hold, T - len(x), 0)))
        self.ref = [torch.tensor(np.stack([pad(r[j], j in (0, 3)) for r in ref]), dtype=torch.float32, device=env.device) for j in range(5)]
        self.peak = torch.zeros(env.n, 3, device=env.device)


class MGateOraclePilot(HGatePilot):
    """Sliding-gate oracle (26 Dec 2026): HGatePilot over the whole course, with every sliding gate (MovingTrackState.gate_mv) planned
    through where it will be when the planned flight gets there. Iterated: plan, read off the time the plan reaches each gate centre,
    move those centres to gate_c + a sin(w t + phase) at that time, plan again (iters times). It knows the future, so its pass rate on
    sliding gates, set against its own rate on still gates, says how many sliding-gate passes are physically flyable. oracle=False is
    the same pilot planned through the gates' positions at time 0 (no timing)."""

    def __init__(self, oracle=True, iters=4, **kw):
        super().__init__(**kw)
        self.oracle, self.iters, self._t = oracle, iters, None

    def _centres(self, env, i, n):
        st = env.course.state
        c0 = (st.gate_c if st.gate_c is not None else st.gate_pos)[i, :n].cpu().double()
        mv = st.gate_mv[i, :n].cpu().double() if getattr(st, "gate_mv", None) is not None else torch.zeros(n, 5, dtype=torch.float64)
        t = torch.zeros(n, dtype=torch.float64) if self._t is None else torch.as_tensor(self._t[:n], dtype=torch.float64)
        return (c0 + mv[:, :3] * torch.sin(mv[:, 3] * t + mv[:, 4])[:, None]).numpy()

    def reset(self, env):
        ref = []
        for i in range(env.n):
            self._t = None
            n = int(env.goal[i])
            for it in range(self.iters if self.oracle else 1):
                pts, free = self.waypoints(env, i)
                r = plan(pts, self.v_max, self.a_lat, self.a_lon, env.cfg.dt, free=free)
                c = self._centres(env, i, n)
                d = np.linalg.norm(r[0][None, :, :] - c[:, None, :], axis=2)        # (n, T): the plan's closest pass to each centre
                self._t = d.argmin(1) * env.cfg.dt
            ref.append(r)
        self._t = None
        T = max(len(r[0]) for r in ref)
        pad = lambda x, hold: np.concatenate((x, np.repeat(x[-1:] * hold, T - len(x), 0)))
        self.ref = [torch.tensor(np.stack([pad(r[j], j in (0, 3)) for r in ref]), dtype=torch.float32, device=env.device) for j in range(5)]
        self.peak = torch.zeros(env.n, 3, device=env.device)


class DiveExpert(HGatePilot):
    """Online (DAgger-style) expert for diving horizontal gates (26 Dec 2026), for PPO's behaviour-cloning term (ppo.expert): it labels the
    states the policy itself visits. Three imitation runs of HGatePilot's recorded dive flights (hgd1-hgd3) did not transfer: the policy
    reaches the dive in states the recordings never show (flat and fast). Here, when an env's next gate is a diving horizontal gate
    (track.hgates, pitch < 0) within `trigger` metres, the pilot plans from the drone's current position and speed (segment=True: the
    dive's entry arc, the gate, its exit, the gate after it), and replans when the drone strays more than `replan` metres from the plan
    (at most every `every` steps). It follows the plan by the nearest point ahead of the last one (`window` samples, `lead` samples
    ahead), not by the clock, so a slow or fast policy still gets a sensible label. Weight 1 while a plan is active and the dive gate or
    the gate after it is next; 0 elsewhere. Planning runs on the CPU for the envs that need it (a GPU sync per call; training only)."""

    def __init__(self, trigger=20.0, replan=1.0, every=20, window=60, lead=3, **kw):
        kw.setdefault("segment", True)
        super().__init__(**kw)
        self.trigger, self.replan_m, self.every, self.window, self.lead = trigger, replan, every, window, lead
        self.ref = None

    def _setup(self, env):
        n, dev = env.n, env.device
        self.T = 64
        self.ref = [torch.zeros(n, self.T, 3, device=dev) for _ in range(3)] + [torch.zeros(n, self.T, device=dev) for _ in range(2)]
        self.length = torch.ones(n, dtype=torch.long, device=dev)
        self.idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.gate = torch.full((n,), -1, dtype=torch.long, device=dev)        # the dive gate of the active plan, -1 none
        self.last = torch.zeros(n, dtype=torch.long, device=dev)              # env.steps when planned
        self.prev_steps = env.steps.clone()
        self.peak = torch.zeros(n, 3, device=dev)

    def _grow(self, T):
        pad = lambda x: torch.cat((x, x[:, -1:].expand(-1, T - x.shape[1], *x.shape[2:])), 1)
        self.ref = [pad(r) for r in self.ref]
        self.T = T

    def _plan(self, env, rows):
        for i in rows:
            pts, free = self.waypoints(env, i)
            r = plan(pts, self.v_max, self.a_lat, self.a_lon, env.cfg.dt, free=free, v_start=float(env.sim.vel[i].norm()))
            L = len(r[0])
            if L > self.T:
                self._grow(L)
            for j in range(5):
                x = torch.as_tensor(np.asarray(r[j], np.float32), device=env.device)
                x = torch.cat((x, x[-1:].expand(self.T - L, *x.shape[1:]))) if L < self.T else x
                if j in (1, 2):         # velocity and acceleration: zero after the end, as HGatePilot pads them
                    x = x.clone()
                    x[L:] = 0.0
                self.ref[j][i] = x
            self.length[i], self.idx[i], self.last[i] = L, 0, int(env.steps[i])
            self.gate[i] = int(env.next_gate[i])

    def _index(self, env):
        return self.idx

    def __call__(self, env, obs):
        from .track import hgates
        if self.ref is None or self.ref[0].shape[0] != env.n:
            self._setup(env)
        st, n, ar = env.course.state, env.n, torch.arange(env.n, device=env.device)
        new_ep = env.steps < self.prev_steps
        self.prev_steps = env.steps.clone()
        G = st.gate_pos.shape[1]
        k = env.next_gate.clamp(max=G - 1)
        dive = (hgates(st) & (st.gate_pitch < 0)).gather(1, k[:, None])[:, 0] & (env.next_gate < env.goal)
        dist = (st.gate_pos[ar, k] - env.sim.pos).norm(dim=1)
        # end plans: new episode, or past the gate after the dive gate
        done = new_ep | (env.next_gate > self.gate + 1) | (self.gate < 0)
        self.gate = torch.where(done, -1, self.gate)
        # nearest point ahead of the current one
        off = torch.arange(self.window, device=env.device)
        cand = (self.idx[:, None] + off[None]).clamp(max=self.T - 1)
        d = (self.ref[0].gather(1, cand[..., None].expand(-1, -1, 3)) - env.sim.pos[:, None]).norm(dim=2)
        j = d.argmin(1)
        self.idx = torch.minimum(cand[ar, j] + self.lead, self.length - 1)
        err = d[ar, j]
        stray = (self.gate >= 0) & (err > self.replan_m) & (env.steps - self.last >= self.every)
        start = (self.gate < 0) & dive & (dist < self.trigger)
        need = (start | stray) & (env.next_gate < env.goal)
        rows = torch.nonzero(need)[:, 0].tolist()
        if rows:
            self._plan(env, rows)
        act = super().__call__(env, obs)
        w = (self.gate >= 0) & (env.next_gate <= self.gate + 1) & (self.idx < self.length - 1)
        return act, w


class MoverOraclePilot(HGatePilot):
    """Moving-obstacle oracle (26 Dec 2026): HGatePilot over the whole course, timed against the moving obstacles. For each course it plans
    the route at several speed caps (v_maxes) and start delays (delays, hovering at the start), predicts where every moving cylinder and
    box (plan motion and bobbing, track.motion_at / zmotion_at) will be at each sample of each plan, and flies the fastest plan whose
    every sample stays `margin` clear of them (drone radius included); if none is clear, the one with the fewest close samples. It knows
    the future. oracle=False flies the first speed cap without delay (no timing). Static obstacles are left to the route (Track.ref)."""

    def __init__(self, oracle=True, v_maxes=(14.0, 12.0, 10.0, 8.5, 7.0, 5.5), delays=(0.0, 0.5, 1.0, 1.5, 2.0), margin=0.45, per_leg=False, **kw):
        kw.setdefault("v_max", v_maxes[0])
        super().__init__(**kw)
        self.oracle, self.v_maxes, self.delays, self.margin, self.per_leg = oracle, v_maxes, delays, margin, per_leg
        self.choice = []

    def _movers(self, env, i):
        st = env.course.state
        if not hasattr(st, "cyl_mv"):
            return None, None
        d = lambda x: x.detach().cpu().double()
        cm = st.cyl_on[i] & (st.cyl_mv[i, :, :2].abs().sum(-1) > 0)
        bm = st.box_on[i] & ((st.box_mv[i, :, :2].abs().sum(-1) > 0) | (st.box_zmv[i, :, 0] != 0))
        cyl = (d(st.cyl_c[i][cm]), d(st.cyl_mv[i][cm]), d(st.cyl_r[i][cm]), d(st.cyl_h[i][cm])) if bool(cm.any()) else None
        bz = torch.where(st.box_zmv[i, :, 0] != 0, st.box_cz[i], st.box_pos[i, :, 2])
        box = (d(st.box_c[i][bm]), d(st.box_mv[i][bm]), d(bz[bm]), d(st.box_zmv[i][bm]), d(st.box_half[i][bm]), d(st.box_yaw[i][bm])) if bool(bm.any()) else None
        return cyl, box

    def close_samples(self, p, t, cyl, box):
        """Number of plan samples (positions p (T,3) at times t (T,)) within margin of a moving obstacle."""
        from .track import motion_at, zmotion_at
        p, t = torch.as_tensor(p, dtype=torch.float64), torch.as_tensor(t, dtype=torch.float64)
        R = self.margin
        hit = torch.zeros(len(t), dtype=torch.bool)
        if cyl is not None:
            c, mv, r, h = cyl
            xy, _ = motion_at(c[None], mv[None], t[:, None])                  # (T,K,2)
            dd = (p[:, None, :2] - xy).norm(dim=-1)
            hit |= ((dd < r + R) & (p[:, None, 2] < h + R)).any(-1)
        if box is not None:
            c, mv, cz, zmv, half, yaw = box
            xy, _ = motion_at(c[None], mv[None], t[:, None])
            z, _ = zmotion_at(cz[None], zmv[None], t[:, None])
            dx, dy = p[:, None, 0] - xy[..., 0], p[:, None, 1] - xy[..., 1]
            cs, sn = yaw.cos(), yaw.sin()
            u, w = cs * dx + sn * dy, -sn * dx + cs * dy
            hit |= ((u.abs() < half[:, 0] + R) & (w.abs() < half[:, 1] + R) & ((p[:, None, 2] - z).abs() < half[:, 2] + R)).any(-1)
        return int(hit.sum())

    def warp(self, r, cyl, box, gates, dt, factors=(1.0, 0.85, 0.7, 0.55, 0.45, 0.35), t0=0.0):
        """Per-leg timing: the plan r (positions along the route with its speed profile) is slowed leg by leg (leg k: the samples up to
        the closest approach to gate k), each leg by the first factor in `factors` whose samples, at the times they are then flown
        (and 0.3 s on), stay clear of the moving obstacles; greedy in leg order. Returns the resampled plan (every dt) and the number
        of close samples left."""
        p, v, acc, yaw, free = r
        T = len(p)
        cut, j0 = [], 0
        for g in gates:
            j = j0 + int(np.argmin(np.linalg.norm(p[j0:] - g[None], axis=1)))
            cut.append(j)
            j0 = j
        cut[-1] = T - 1
        f = np.ones(T)
        bad_total, start = 0, 0
        tcur = t0
        for j in cut:
            seg = slice(start, j + 1)
            n = j + 1 - start
            choice, bad_best = factors[-1], None
            for fac in factors:
                t = tcur + np.arange(n) * dt / fac
                ext = min(T - 1, j + int(0.3 / dt))
                tt = np.concatenate((t, t[-1] + np.arange(1, ext - j + 1) * dt / fac)) if ext > j else t
                bad = self.close_samples(p[start:ext + 1], tt, cyl, box)
                if bad_best is None or bad < bad_best:
                    choice, bad_best = fac, bad
                if bad == 0:
                    break
            f[seg] = choice
            bad_total += bad_best
            tcur += n * dt / choice
            start = j + 1
        tw = t0 + np.concatenate(([0.0], np.cumsum(dt / f[:-1])))          # time of each original sample
        tn = np.arange(tw[0], tw[-1], dt)
        idx = np.clip(np.searchsorted(tw, tn, side="right") - 1, 0, T - 1)
        a_ = np.clip((tn - tw[idx]) / np.maximum(np.diff(np.append(tw, tw[-1] + dt))[idx], 1e-9), 0, 1)[:, None]
        nxt = np.minimum(idx + 1, T - 1)
        P = p[idx] * (1 - a_) + p[nxt] * a_
        V = v[idx] * f[idx][:, None]
        A = acc[idx] * (f[idx] ** 2)[:, None]
        return (P, V, A, yaw[idx], free[idx]), bad_total

    def reset(self, env):
        ref, self.choice = [], []
        dt = env.cfg.dt
        for i in range(env.n):
            pts, free = self.waypoints(env, i)
            cyl, box = self._movers(env, i) if self.oracle else (None, None)
            if self.oracle and self.per_leg and (cyl is not None or box is not None):
                r0 = plan(pts, self.v_maxes[0], self.a_lat, self.a_lon, dt, free=free)
                n = int(env.goal[i])
                gates = env.course.state.gate_pos[i, :n].cpu().numpy().astype(np.float64)
                r, bad = self.warp(r0, cyl, box, gates, dt)
                self.choice.append(("warp", 0.0, bad))
                ref.append(r)
                continue
            best = None
            plans = {}
            for v in (self.v_maxes if self.oracle else self.v_maxes[:1]):
                plans[v] = plan(pts, v, self.a_lat, self.a_lon, dt, free=free)
            for v, r in plans.items():
                for dl in (self.delays if (self.oracle and (cyl is not None or box is not None)) else (0.0,)):
                    k = int(round(dl / dt))
                    t = (np.arange(len(r[0])) + k) * dt
                    bad = self.close_samples(r[0], t, cyl, box) if (cyl is not None or box is not None) else 0
                    key = (bad, len(r[0]) + k)              # clear first, then fastest
                    if best is None or key < best[0]:
                        best = (key, v, dl, r, k)
                    if bad == 0:
                        break                               # the shortest clear delay for this speed
                if best[0][0] == 0 and v == next(iter(plans)):
                    break                                   # the fastest cap is clear without more search
            _, v, dl, r, k = best
            if k:                                           # hover at the start for the delay
                r = tuple(np.concatenate((np.repeat(x[:1] * (1.0 if j in (0, 3) else 0.0), k, 0), x)) for j, x in enumerate(r))
            self.choice.append((v, dl, best[0][0]))
            ref.append(r)
        T = max(len(r[0]) for r in ref)
        pad = lambda x, hold: np.concatenate((x, np.repeat(x[-1:] * hold, T - len(x), 0)))
        self.ref = [torch.tensor(np.stack([pad(r[j], j in (0, 3)) for r in ref]), dtype=torch.float32, device=env.device) for j in range(5)]
        self.peak = torch.zeros(env.n, 3, device=env.device)


def obstacle_clearance(p, t, cyl, box):
    """Signed clearance (m, negative inside) from points to obstacles at known times, the obstacles moving as Track.advance moves them.
    p (N,C,J,3) points, t (N,J) seconds since the episode began. cyl = (c (N,K,2), mv (N,K,4), r, h, on (N,K)): upright cylinders on the
    ground (z from 0 to h), centre xy(t) = c + mv[:2] sin(mv[2] t + mv[3]) (track.motion_at). box = (c (N,L,2), mv (N,L,4), cz, zmv (N,L,3),
    half (N,L,3), yaw, on): centre xy(t) as the cylinders, z(t) = cz + zmv[0] sin(zmv[1] t + zmv[2]) (track.zmotion_at), rotated by yaw
    about z. Exact signed distances (cylinder: radial and top; box: in its own frame). Slots that are off count as far away.
    Returns (N,C,J): the least clearance over all obstacles."""
    from .track import motion_at, zmotion_at
    big = torch.tensor(1e3, device=p.device, dtype=p.dtype)
    out = torch.full(p.shape[:3], 1e3, device=p.device, dtype=p.dtype)
    if cyl is not None and cyl[0].shape[1]:
        c, mv, r, h, on = cyl
        xy, _ = motion_at(c[:, None], mv[:, None], t[..., None])                       # (N,J,K,2)
        d = p[:, :, :, None, :2] - xy[:, None]                                          # (N,C,J,K,2)
        dr = d.norm(dim=-1) - r[:, None, None]
        dz = p[:, :, :, None, 2] - h[:, None, None]
        q = torch.stack((dr, dz), -1)
        sd = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
        out = torch.minimum(out, torch.where(on[:, None, None], sd, big).min(-1).values)
    if box is not None and box[0].shape[1]:
        c, mv, cz, zmv, half, yaw, on = box
        xy, _ = motion_at(c[:, None], mv[:, None], t[..., None])                        # (N,J,L,2)
        z, _ = zmotion_at(cz[:, None], zmv[:, None], t[..., None])                     # (N,J,L)
        dx = p[:, :, :, None, 0] - xy[:, None, ..., 0]
        dy = p[:, :, :, None, 1] - xy[:, None, ..., 1]
        dz = p[:, :, :, None, 2] - z[:, None]
        cs, sn = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
        q = torch.stack(((cs * dx + sn * dy).abs(), (-sn * dx + cs * dy).abs(), dz.abs()), -1) - half[:, None, None]
        sd = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
        out = torch.minimum(out, torch.where(on[:, None, None], sd, big).min(-1).values)
    return out


class DodgePilot(HGatePilot):
    """Space-time dodging oracle for moving obstacles (27 Dec 2026). HGatePilot's whole-course plan is the reference; every `every` steps
    each env samples candidate manoeuvres over the next `horizon` seconds: a lateral and a vertical offset from the reference (reached along
    a smoothstep whose duration grows with the distance to go, the whole offset fading to 0 between gate_clear[1] and gate_clear[0] seconds (on the base plan's clock) before and after a gate pass and on free (loop) arcs),
    times a progress-speed scale (ramped from the current one over 0.4 s). Each candidate is rolled forward against the obstacles of the
    previous, current and next leg at the times they will be there (their motion is deterministic: track.motion_at / zmotion_at), and the
    cheapest one whose clearance stays above drone radius + margin is flown (cost: offsets, slowing down, switching, low clearance; if
    none is clear, the one with the most clearance). The chosen manoeuvre is tracked by Pilot's controller. It knows the future. Batched
    over envs on the env's device; the base plan is made on the CPU at reset like HGatePilot's. One episode per env (reset() per batch)."""

    def __init__(self, lats=(-3.0, -2.0, -1.25, -0.6, 0.0, 0.6, 1.25, 2.0, 3.0), verts=(-0.8, 0.0, 0.8), scales=(0.5, 0.75, 1.0),
                 horizon=1.5, every=5, check_every=6, margin=0.2, margin_static=0.03, gate_clear=(0.15, 0.8), a_dev=15.0, w_lat=1.0, w_vert=1.5, w_slow=4.0,
                 w_switch=0.5, w_clear=6.0, clear_soft=0.5, z_min=0.6, **kw):
        super().__init__(**kw)
        self.lats, self.verts, self.scales = lats, verts, scales
        self.horizon, self.every, self.check_every, self.margin, self.gate_clear = horizon, every, check_every, margin, gate_clear
        self.w = dict(lat=w_lat, vert=w_vert, slow=w_slow, switch=w_switch, clear=w_clear)
        self.clear_soft, self.z_min, self.a_dev, self.margin_static = clear_soft, z_min, a_dev, margin_static

    def reset(self, env):
        super().reset(env)                                  # self.ref: the base plan (N,T,...)
        dev, N = env.device, env.n
        self.base = self.ref
        p, v = self.base[0], self.base[1]
        T = p.shape[1]
        tan = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        lat = torch.stack((-tan[..., 1], tan[..., 0], torch.zeros_like(tan[..., 0])), -1)
        nl = lat.norm(dim=-1, keepdim=True)
        # where the path is (near) vertical or standing still the lateral axis is undefined: carry the last good one forward
        good = (nl[..., 0] > 0.3).float()
        idx = torch.arange(T, device=dev)[None].expand(N, -1)
        last = torch.cummax(torch.where(good > 0, idx, torch.zeros_like(idx)), 1).values
        lat = lat / nl.clamp(min=1e-6)
        self.lat_axis = torch.gather(lat, 1, last[..., None].expand(-1, -1, 3))
        st = env.course.state
        G = st.gate_pos.shape[1]
        gm = torch.arange(G, device=dev)[None] < env.goal[:, None]
        # time (s) from each sample to the plan's closest pass of the nearest gate ahead and since the last one behind
        dg = (p[:, :, None] - st.gate_pos[:, None]).norm(dim=-1).masked_fill(~gm[:, None], 1e3)          # (N,T,G)
        tpass = dg.argmin(1).float()                                                                      # (N,G) sample of each pass
        tpass = tpass.masked_fill(~gm, 1e9)
        ti = idx.float()[..., None]
        dt = env.cfg.dt
        ahead = ((tpass[:, None] - ti).masked_fill(tpass[:, None] < ti, 1e9)).min(-1).values * dt
        behind = ((ti - tpass[:, None]).masked_fill(tpass[:, None] > ti, 1e9)).min(-1).values * dt
        a0, a1 = self.gate_clear
        self.taper = (((ahead - a0) / (a1 - a0)).clamp(0, 1) * ((behind - a0) / (a1 - a0)).clamp(0, 1)
                      * (self.base[4] <= 0).float())                                                    # (N,T)
        self.idx = torch.zeros(N, dtype=torch.long, device=dev)
        self.choice = torch.zeros(N, 3, device=dev)
        self.choice[:, 2] = 1.0
        self.H = int(round(self.horizon / env.cfg.dt))
        self.plan_ref = [torch.zeros(N, self.H, 3, device=dev) for _ in range(3)] + [torch.zeros(N, self.H, device=dev) for _ in range(2)]
        self.k = 0
        self.t_plan = env.steps.clone()
        self.min_clear = torch.full((N,), 1e3, device=dev)
        self.last_clear = torch.full((N,), 1e3, device=dev)
        self.peak = torch.zeros(N, 3, device=dev)
        self.ref = self.plan_ref

    def _obstacles(self, env):
        from .track import per_leg
        st = env.course.state
        G = st.gate_yaw.shape[1]
        kc, kb = per_leg(st)
        legs = (env.next_gate[:, None] + torch.tensor([-1, 0, 1], device=env.device)[None]).clamp(0, G - 1)     # (N,3)
        def take(x, k, idx):
            sl = (legs[..., None] * k + torch.arange(k, device=env.device)).reshape(env.n, -1)                  # (N,3k)
            if x.dim() == 2:
                return torch.gather(x, 1, sl)
            return torch.gather(x, 1, sl[..., None].expand(-1, -1, x.shape[-1]))
        moving = hasattr(st, "cyl_mv") and st.cyl_mv is not None
        z4 = lambda x: torch.zeros(*x.shape[:2], 4, device=env.device)
        cc = st.cyl_c if moving else st.cyl_xy
        cm = st.cyl_mv if moving else z4(st.cyl_xy)
        cyl = (take(cc, kc, 0), take(cm, kc, 0), take(st.cyl_r, kc, 0), take(st.cyl_h, kc, 0), take(st.cyl_on, kc, 0)) if kc else None
        if kb:
            bc = st.box_c if moving else st.box_pos[..., :2]
            bm = st.box_mv if moving else z4(st.box_pos)
            zmv = getattr(st, "box_zmv", None)
            if zmv is None:
                zmv = torch.zeros(*st.box_yaw.shape, 3, device=env.device)
            cz = torch.where(zmv[..., 0] != 0, st.box_cz, st.box_pos[..., 2]) if getattr(st, "box_cz", None) is not None else st.box_pos[..., 2]
            box = (take(bc, kb, 0), take(bm, kb, 0), take(cz, kb, 0), take(zmv, kb, 0), take(st.box_half, kb, 0), take(st.box_yaw, kb, 0), take(st.box_on, kb, 0))
        else:
            box = None
        return cyl, box

    def _candidates(self, env, dense):
        """Positions (N,C,H,3) of every candidate at τ = 0..H-1 steps, its yaw (N,C,H) and free flag, and (lat, vert, scale) (C,3)."""
        dev, dt, N = env.device, env.cfg.dt, env.n
        T = self.base[0].shape[1]
        L, V, S = (torch.tensor(x, device=dev) for x in (self.lats, self.verts, self.scales))
        grid = torch.stack(torch.meshgrid(L, V, S, indexing="ij"), -1).reshape(-1, 3)          # (C,3)
        tau = torch.arange(self.H, device=dev, dtype=torch.float32) * dt                         # (H,)
        ar = torch.arange(N, device=dev)
        pr, vr = self.base[0][ar, self.idx], self.base[1][ar, self.idx]
        dev_ = env.sim.pos - pr
        lat0 = (dev_ * self.lat_axis[ar, self.idx]).sum(-1)
        vert0 = dev_[:, 2]
        sig0 = (env.sim.vel.norm(dim=-1) / vr.norm(dim=-1).clamp(min=1.0)).clamp(0.3, 1.3)   # current progress rate
        ts = 0.4
        sc = grid[:, 2][None, :, None]
        s0 = sig0[:, None, None]
        tt = tau[None, None]
        prog = torch.where(tt < ts, s0 * tt + (sc - s0) * tt * tt / (2 * ts), s0 * ts + (sc - s0) * ts / 2 + sc * (tt - ts))   # (N,C,H) s
        fi = (self.idx[:, None, None].float() + prog / dt).clamp(max=T - 1)
        i0 = fi.floor().long()
        i1 = (i0 + 1).clamp(max=T - 1)
        fr = (fi - i0.float())[..., None]
        g = lambda x, i: torch.gather(x, 1, i.reshape(N, -1)[..., None].expand(-1, -1, x.shape[-1])).reshape(*i.shape, x.shape[-1])
        g1 = lambda x, i: torch.gather(x, 1, i.reshape(N, -1)).reshape(i.shape)
        base = g(self.base[0], i0) * (1 - fr) + g(self.base[0], i1) * fr
        lax = g(self.lat_axis, i0)
        tap = g1(self.taper, i0)
        def offs(o, o0):
            dur = 0.35 + 0.25 * (o[None, :, None] - o0[:, None, None]).abs()
            s = (tt / dur).clamp(max=1.0)
            s = s * s * (3 - 2 * s)
            return (o0[:, None, None] * (1 - s) + o[None, :, None] * s) * tap
        lat = offs(grid[:, 0], lat0)
        vert = offs(grid[:, 1], vert0)
        pos = base + lat[..., None] * lax + vert[..., None] * torch.tensor([0.0, 0.0, 1.0], device=dev)
        self._basepos = base
        return pos, g1(self.base[3], i0), g1(self.base[4], i0), grid

    def _replan(self, env):
        dev, dt, N = env.device, env.cfg.dt, env.n
        pos, yaw, free, grid = self._candidates(env, True)
        C = grid.shape[0]
        sub = pos[:, :, ::self.check_every]                                                     # (N,C,J,3)
        t = (env.steps.float()[:, None] + torch.arange(0, self.H, self.check_every, device=dev)[None].float()) * dt
        cyl, box = self._obstacles(env)
        r0 = env.course.cfg.drone_radius
        # moving obstacles need `margin` (tracking error, timing); static ones only margin_static (the base route already skirts them)
        mov_c = cyl[1][..., :2].abs().sum(-1) > 0 if cyl is not None else None
        mov_b = (box[1][..., :2].abs().sum(-1) > 0) | (box[3][..., 0] != 0) if box is not None else None
        sel = lambda o, m, keep: None if o is None else o[:-1] + ((o[-1] & (m if keep else ~m)),)
        c_mov = obstacle_clearance(sub, t, sel(cyl, mov_c, True), sel(box, mov_b, True)) - (r0 + self.margin)
        c_sta = obstacle_clearance(sub, t, sel(cyl, mov_c, False), sel(box, mov_b, False)) - (r0 + self.margin_static)
        lo = torch.tensor(env.course.cfg.bounds_lo, device=dev)
        hi = torch.tensor(env.course.cfg.bounds_hi, device=dev)
        wall = torch.minimum((sub - lo).min(-1).values, (hi - sub).min(-1).values) - r0
        clear = torch.minimum(torch.minimum(c_mov, c_sta), torch.minimum(wall, sub[..., 2] - self.z_min))   # spare clearance
        cmin = clear.min(-1).values                                                            # (N,C)
        need = 0.0
        w = self.w
        same = (grid[None] - self.choice[:, None]).abs().sum(-1) < 1e-4
        cost = (w["lat"] * grid[None, :, 0].abs() + w["vert"] * grid[None, :, 1].abs() + w["slow"] * (1 - grid[None, :, 2])
                + w["switch"] * (~same).float() + w["clear"] * (self.clear_soft - c_mov.min(-1).values).clamp(min=0))
        cost = cost + 1e3 * (need - cmin).clamp(min=0)                    # not clear: the least shortfall wins
        # flyable: the offsets' own acceleration (second difference against the base path's) stays within a_dev
        dtc = self.check_every * dt
        dev_p = sub - self._basepos[:, :, ::self.check_every]                                    # each candidate's offset from its own base
        acc = (dev_p[:, :, 2:] - 2 * dev_p[:, :, 1:-1] + dev_p[:, :, :-2]).norm(dim=-1).max(-1).values / (dtc * dtc)
        cost = cost + 2e3 * ((acc - self.a_dev) / self.a_dev).clamp(min=0)
        j = cost.argmin(1)
        ar = torch.arange(N, device=dev)
        self.choice = grid[j]
        self.last_clear = cmin[ar, j]
        self.min_clear = torch.minimum(self.min_clear, cmin[ar, j])
        P = pos[ar, j]                                                                        # (N,H,3)
        Vv = torch.cat(((P[:, 1:] - P[:, :-1]) / dt, ((P[:, -1:] - P[:, -2:-1]) / dt)), 1)
        Aa = torch.cat(((Vv[:, 1:] - Vv[:, :-1]) / dt, torch.zeros_like(Vv[:, :1])), 1)
        # the first samples hold the drone's own position (the offsets start from it): aim at its velocity there instead of a jump
        self.plan_ref = [P, Vv, Aa, yaw[ar, j], free[ar, j]]
        self.ref = self.plan_ref
        self.t_plan = env.steps.clone()

    def _index(self, env):
        return (env.steps - self.t_plan + 1).clamp(0, self.H - 1)

    def __call__(self, env, obs):
        N, dev = env.n, env.device
        ar = torch.arange(N, device=dev)
        T = self.base[0].shape[1]
        win = 60
        cand = (self.idx[:, None] + torch.arange(win, device=dev)[None]).clamp(max=T - 1)
        d = (self.base[0].gather(1, cand[..., None].expand(-1, -1, 3)) - env.sim.pos[:, None]).norm(dim=-1)
        self.idx = cand[ar, d.argmin(1)]
        if self.k % self.every == 0:
            self._replan(env)
        self.k += 1
        return super().__call__(env, obs)
