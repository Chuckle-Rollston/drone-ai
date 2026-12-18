"""Vectorised two-gate race course: layouts, gate checks, swept collisions, obstacle observations.

Gate rule (see ``Course.check``)
--------------------------------
Coordinates are in the gate frame (x = required pass direction, see ``to_gate``). A crossing is a path segment going
from x < 0 to x >= 0, so a point resting exactly on the plane is already "through" and each physical
crossing is seen exactly once, even when split over two steps. For the gate indexed by ``next_gate``:

* PASS: + crossing with |y| and |z| < gate_half - drone_radius at the exact segment/plane intersection.
* MISS, MISSED_GATE:
    - + crossing that is not a pass, within ``miss_lateral`` metres sideways of the gate (any height), or
    - being more than ``miss_overshoot`` metres behind the plane anywhere (no lateral limit).
  On a tilted gate the frame's z axis leans over by |sin tilt|, so both limits also apply to |sin tilt| times the in-plane
  distance: a horizontal gate is missed by going up through its plane within ``miss_lateral`` of the frame, or by being more
  than ``miss_overshoot`` above it within ``miss_lateral`` of its centre. For tilt 0 the extra conditions are always true.
  The plane of a yawed gate sweeps across the legitimate approach area far to the side, so a distant
  crossing alone is not a miss: the drone may still loop round in front. It becomes one once the drone
  is clearly behind the gate. This also catches flying to gate 2 without having passed gate 1.
* MISS, BACKWARDS:
    - crossing the next gate's plane + to - inside its opening, or
    - leaving completely (sphere clear of the frame depth) backwards through the opening of the gate that
      was just passed. This uses a plane further back than the pass plane, so jitter in a gate is harmless.
* LOOP: when the next gate stands within ``loop_dist`` of the one just passed (a power loop through the same gate again, or
  into the gate beside it), the drone has to go past the plane and round, so "behind" only counts beyond ``loop_overshoot``.
  The way back must go over the top: crossing the plane backwards anywhere lower than the top of the frame (round the side)
  is a miss. Going over the top instead of through is still a miss by the crossing rule; through the gate just passed again,
  when the loop leads to the gate beside it, is a miss too.
* After both gates are passed (next_gate == 2) only crashes are reported.

At most one of passed / missed / crashed is set per env and step; crash beats pass beats miss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch


class Reason(IntEnum):
    """Value of ``check()['reason']``. If several crashes occur in one step the lowest code is reported."""
    NONE = 0            # nothing happened, or a clean pass
    HIT_GATE = 1        # crash: frame bar of either gate
    HIT_CYLINDER = 2    # crash
    HIT_BOX = 3         # crash
    HIT_GROUND = 4      # crash
    OUT_OF_BOUNDS = 5   # crash: arena side walls / ceiling, or non-finite position
    MISSED_GATE = 6     # miss: went past the next gate outside its opening
    BACKWARDS = 7       # miss: went through a gate the wrong way


@dataclass
class CourseState:
    gate_pos: torch.Tensor   # (N,2,3) opening centre
    gate_yaw: torch.Tensor   # (N,2)
    cyl_xy: torch.Tensor     # (N,C,2)
    cyl_r: torch.Tensor      # (N,C)
    cyl_h: torch.Tensor      # (N,C) height, standing on the ground
    cyl_on: torch.Tensor     # (N,C) bool
    box_pos: torch.Tensor    # (N,B,3) centre
    box_half: torch.Tensor   # (N,B,3) half extents
    box_yaw: torch.Tensor    # (N,B)
    box_on: torch.Tensor     # (N,B) bool
    start_pos: torch.Tensor  # (N,3)
    start_yaw: torch.Tensor  # (N,)
    gate_tilt: torch.Tensor = None   # (N,2) pitch of the pass direction, rad: +pi/2 = horizontal gate flown upwards. None = 0

    def __post_init__(self):
        if self.gate_tilt is None:
            self.gate_tilt = torch.zeros_like(self.gate_yaw)


@dataclass
class CourseCfg:
    gate_half: float = 0.76      # inner half-opening
    gate_border: float = 0.20    # frame width
    gate_depth: float = 0.10     # full depth
    drone_radius: float = 0.17
    bounds_lo: tuple = (-4.0, -8.0, 0.0)
    bounds_hi: tuple = (46.0, 8.0, 6.0)
    num_cyl: int = 4
    num_box: int = 2
    # miss rule
    miss_lateral: float = 3.0
    miss_overshoot: float = 2.0
    loop_dist: float = 5.0       # a gate this close to the previous one is reached by a loop (track.py, courses.py)
    loop_overshoot: float = 8.0
    # collision sweep: segments are subdivided so that a step of max_step_len is sampled at least this finely.
    # The deepest contact that can slip between samples is sweep_spacing^2 / (8 * drone_radius) = 0.3 mm.
    max_step_len: float = 0.30   # 30 m/s for 10 ms
    sweep_spacing: float = 0.02
    far: float = 50.0            # obstacle_obs sentinel distance for switched-off obstacles
    # layout spacing, all measured in plan view to an obstacle's bounding circle
    min_gap: float = 1.2         # obstacle to obstacle / side wall / gate frame
    gate_clear: float = 2.0      # length of the approach and exit corridor of each gate
    corridor_half: float = 1.2   # half width of that corridor
    start_clear: float = 2.0
    num_candidates: int = 8


def _any(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).any(1)


def to_gate(dx, dy, dz, cy, sy, ct, st):
    """World offset from a gate centre -> gate frame. The ONE convention for every user of gates (checks, observations,
    renderer, map): first yaw about world z, then tilt about the gate's own y axis (left), which stays horizontal.
        x (pass direction) = (cos t cos y, cos t sin y, sin t)     tilt +pi/2: upwards through a horizontal gate, -pi/2: downwards
        y (left)           = (-sin y, cos y, 0)
        z (top edge)       = (-sin t cos y, -sin t sin y, cos t)   for tilt +pi/2 it points back along the heading
    With cos t = 1, sin t = 0 the result equals the yaw-only frame bit for bit (finite inputs)."""
    x, y = dx * cy + dy * sy, dy * cy - dx * sy
    return x * ct + dz * st, y, dz * ct - x * st


def gate_axes(yaw, tilt):
    """World x, y, z axes (...,3) of gate frames (see to_gate)."""
    cy, sy, ct, st = yaw.cos(), yaw.sin(), tilt.cos(), tilt.sin()
    zero = torch.zeros_like(cy)
    return (torch.stack((ct * cy, ct * sy, st), -1), torch.stack((-sy, cy, zero), -1), torch.stack((-st * cy, -st * sy, ct), -1))


class Course:
    def __init__(self, num_envs: int, device, cfg: CourseCfg | None = None, seed: int = 0):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.cfg = cfg = cfg or CourseCfg()
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self._lo = torch.tensor(cfg.bounds_lo, dtype=torch.float32, device=self.device)
        self._hi = torch.tensor(cfg.bounds_hi, dtype=torch.float32, device=self.device)
        O = cfg.num_cyl + cfg.num_box
        self._far = torch.tensor((cfg.far, 0.0, 0.0, cfg.far), device=self.device)
        # Probability that each slot is placed on the start -> gate 1 leg rather than between the gates.
        p = [0.0] * O
        if cfg.num_cyl > 1:
            p[cfg.num_cyl - 1] = 1.0
        if cfg.num_box > 1:
            p[O - 1] = 0.5
        self._first_leg_p = torch.tensor(p, device=self.device)
        self._cand_w = torch.arange(cfg.num_candidates, 0, -1, dtype=torch.float32, device=self.device)
        self._sub_t: dict[int, torch.Tensor] = {}
        self.state: CourseState = self._sample(torch.zeros(num_envs, device=self.device))

    # ------------------------------------------------------------------ layout
    def reset(self, mask: torch.Tensor, difficulty: torch.Tensor) -> None:
        """Resample the layouts of envs where mask is True. The CourseState object is kept, its tensors replaced."""
        new, old = self._sample(difficulty), self.state
        for k, v in vars(new).items():
            o = getattr(old, k)
            setattr(old, k, torch.where(mask.view(-1, *([1] * (v.dim() - 1))), v, o))

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(self.num_envs, *shape, generator=self.gen, device=self.device)

    def _sample(self, difficulty: torch.Tensor) -> CourseState:
        cfg, N, C, B, T = self.cfg, self.num_envs, self.cfg.num_cyl, self.cfg.num_box, self.cfg.num_candidates
        O = C + B
        d = difficulty.to(torch.float32).clamp(0, 1)
        lerp = lambda a, b: a + (b - a) * d

        # Start and gates.
        u = self._rand(14) * 2 - 1
        start_pos = torch.stack((0.3 * u[:, 0], 0.4 * u[:, 1], 1.25 + 0.25 * u[:, 2]), -1)
        start_yaw = lerp(0.05, 0.15) * u[:, 3]
        jx, jz, zc, yaw = lerp(0.3, 1.5), lerp(0.2, 0.95), lerp(1.5, 2.05), lerp(0.05, math.radians(30))
        gate_pos = torch.stack((
            8 + jx * u[:, 4], lerp(0.3, 2.0) * u[:, 5], zc + jz * u[:, 6],
            22 + jx * u[:, 7], lerp(0.3, 4.0) * u[:, 8], zc + jz * u[:, 9]), -1).view(N, 2, 3)
        gate_yaw = yaw[:, None] * u[:, 10:12]

        # Obstacle shapes.
        a = self._rand(O, 5)
        cyl_r = 0.15 + 0.25 * a[:, :C, 0]
        cyl_h = 2.0 + 4.0 * a[:, :C, 1]
        b = a[:, C:]
        ground = b[..., 3] < 0.5
        hz = torch.where(ground, 0.6 + 1.0 * b[..., 2], 0.25 + 0.5 * b[..., 2])
        # Floating boxes keep at least min_gap underneath.
        bz = torch.where(ground, hz, hz + cfg.min_gap + 0.1 + 1.2 * b[..., 4])
        box_half = torch.stack((0.15 + 0.35 * b[..., 0], 0.25 + 0.45 * b[..., 1], hz), -1)
        box_yaw = (self._rand(B) * 2 - 1) * math.pi
        R = torch.cat((cyl_r, box_half[..., :2].norm(dim=-1)), 1)                # bounding circle (N,O)

        # Candidate positions, scattered about the straight line of the leg each obstacle belongs to.
        slot = self._rand(O, 2)
        first = slot[..., 0] < self._first_leg_p
        g1, g2, s0 = gate_pos[:, None, 0, :2], gate_pos[:, None, 1, :2], start_pos[:, None, :2]
        A = torch.where(first[..., None], s0, g1)
        D = torch.where(first[..., None], g1, g2) - A                            # (N,O,2)
        c = self._rand(O, T, 3)
        t = torch.where(first[..., None], 0.30 + 0.35 * c[..., 0], 0.22 + 0.56 * c[..., 0])
        # Sum of two uniforms is triangular, peaked on the line; the widths set how
        # often the gate-to-gate line is blocked (about 60 % at difficulty 1).
        lat = (c[..., 1] + c[..., 2] - 1) * torch.where(first[..., None], 3.5, 3.4)
        nrm = torch.stack((-D[..., 1], D[..., 0]), -1) / D.norm(dim=-1, keepdim=True)
        P = A[:, :, None] + t[..., None] * D[:, :, None] + lat[..., None] * nrm[:, :, None]   # (N,O,T,2)

        # Constraints that do not involve other obstacles.
        Re = R[..., None]
        ok = (P - s0[:, None]).norm(dim=-1) >= Re + cfg.start_clear
        ok &= (P[..., 1] - Re >= self._lo[1] + cfg.min_gap) & (P[..., 1] + Re <= self._hi[1] - cfg.min_gap)
        rel = P[:, :, :, None] - gate_pos[:, None, None, :, :2]                   # (N,O,T,2,2)
        cg, sg = torch.cos(gate_yaw)[:, None, None], torch.sin(gate_yaw)[:, None, None]
        gx = rel[..., 0] * cg + rel[..., 1] * sg
        gy = rel[..., 1] * cg - rel[..., 0] * sg
        over = torch.relu(gx.abs() - cfg.gate_clear)
        ok &= (over * over + gy * gy >= (Re[..., None] + cfg.corridor_half) ** 2).all(-1)
        frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
        ok &= (gx * gx + gy * gy >= (Re[..., None] + frame) ** 2).all(-1)

        # Which slots this difficulty wants: a random subset of size floor(6 d + u).
        rank = (slot[:, :, None, 1] > slot[:, None, :, 1]).sum(-1)
        want = rank < torch.floor(d * O + (u[:, 12] + 1) * 0.5)[:, None]

        # Greedy placement in a fixed order (boxes first, they are the largest): first legal candidate wins.
        pos, on = [None] * O, [None] * O
        done: list[int] = []
        for i in [*range(C, O), *range(C)]:
            legal = ok[:, i]
            if done:
                q = torch.stack([pos[j] for j in done], 1)                        # (N,J,2)
                q_on = torch.stack([on[j] for j in done], 1)
                need = R[:, i, None] + torch.stack([R[:, j] for j in done], 1) + cfg.min_gap
                dist2 = ((P[:, i, :, None] - q[:, None]) ** 2).sum(-1)             # (N,T,J)
                legal = legal & ((dist2 >= (need * need)[:, None]) | ~q_on[:, None]).all(-1)
            k = (legal * self._cand_w).argmax(1)
            pos[i] = P[:, i].gather(1, k[:, None, None].expand(-1, 1, 2)).squeeze(1)
            on[i] = legal.any(1) & want[:, i]
            done.append(i)
        xy = torch.stack(pos, 1)
        ons = torch.stack(on, 1)
        return CourseState(gate_pos, gate_yaw, xy[:, :C], cyl_r, cyl_h, ons[:, :C],
                           torch.cat((xy[:, C:], bz[..., None]), -1), box_half, box_yaw, ons[:, C:],
                           start_pos, start_yaw)

    # ------------------------------------------------------------------ checks
    def check(self, path: torch.Tensor, next_gate: torch.Tensor) -> dict[str, torch.Tensor]:
        """path (N,K>=2,3) consecutive positions, next_gate (N,) in {0,1,2}. See the module docstring for the rules."""
        return self._check(path, self.state, next_gate.clamp(max=1), (next_gate - 1).clamp(min=0), next_gate < 2, next_gate == 1)

    def _check(self, path, st, g, h, active, has_prev):
        """g, h: indices into st of the next gate and the one before it. active: gates remain. has_prev: h may be left backwards."""
        cfg, r = self.cfg, self.cfg.drone_radius
        N, K, _ = path.shape
        inner, outer = cfg.gate_half, cfg.gate_half + cfg.gate_border

        # ---- sample the sweep: (N,M,3)
        if K not in self._sub_t:
            n = max(1, math.ceil(cfg.max_step_len / ((K - 1) * cfg.sweep_spacing) - 1e-6))
            self._sub_t[K] = (torch.arange(n, device=self.device, dtype=torch.float32) / n).view(1, 1, n, 1)
        seg = path[:, 1:] - path[:, :-1]
        pts = (path[:, :-1, None] + seg[:, :, None] * self._sub_t[K]).flatten(1, 2)
        pts = torch.cat((pts, path[:, -1:]), 1)[:, :, None]                       # (N,M,1,3)

        # ---- gate frames. |y|,|z| symmetry makes the 4 bars one square ring; this is its exact distance.
        trig = [f(a) for a in (st.gate_yaw, st.gate_tilt) for f in (torch.cos, torch.sin)]      # cos y, sin y, cos t, sin t (N,G)
        ring = self._ring_dist2(*self._to_gate(pts, st.gate_pos[:, None], *[c[:, None] for c in trig]))
        hit_gate = _any(ring <= r * r)

        # ---- obstacles and arena
        rho = (pts[..., :2] - st.cyl_xy[:, None]).norm(dim=-1)
        a = torch.relu(rho - st.cyl_r[:, None])
        b = torch.relu(pts[..., 2] - st.cyl_h[:, None])
        hit_cyl = _any((a * a + b * b <= r * r) & st.cyl_on[:, None])
        rel = pts - st.box_pos[:, None]
        cb, sb = torch.cos(st.box_yaw)[:, None], torch.sin(st.box_yaw)[:, None]
        loc = torch.stack((rel[..., 0] * cb + rel[..., 1] * sb, rel[..., 1] * cb - rel[..., 0] * sb, rel[..., 2]), -1)
        q = torch.relu(loc.abs() - st.box_half[:, None])
        hit_box = _any(((q * q).sum(-1) <= r * r) & st.box_on[:, None])
        # Planes: path vertices suffice. Written as ~(inside) so that NaN counts as outside.
        ground = _any(path[..., 2] <= self._lo[2] + r)
        inside = (path > self._lo + r) & (path < self._hi - r)
        oob = ~inside.flatten(1).all(1)

        # ---- gate logic on the exact segments, for the next gate (g) and the one before it (h)
        idx = torch.stack((g, h), 1)
        gp = st.gate_pos.gather(1, idx[..., None].expand(-1, -1, 3))
        tg = [c.gather(1, idx)[:, None] for c in trig]
        X, Y, Z = self._to_gate(path[:, :, None], gp[:, None], *tg)
        lean = tg[3][:, 0].abs()                                                  # |sin tilt| (N,2): 0 for upright gates

        x0, x1 = X[:, :-1, 0], X[:, 1:, 0]
        up, down = (x0 < 0) & (x1 >= 0), (x0 >= 0) & (x1 < 0)
        yc, zc = self._at_plane(X[..., 0], Y[..., 0], Z[..., 0], 0.0)
        m = torch.maximum(yc.abs(), zc.abs())
        ev_pass = up & (m < inner - r)
        ev_miss = up & ~ev_pass & (yc.abs() < cfg.miss_lateral) & ((zc * lean[:, None, 0]).abs() < cfg.miss_lateral)
        ev_back = down & (m < inner)
        ev = ev_pass | ev_miss | ev_back
        first = ev & (ev.cumsum(1) == 1)                                          # earliest event decides
        passed = (first & ev_pass).any(1) & active
        # Exact frame contact at the crossing itself, so no near-limit crossing depends on sweep sampling.
        graze = (up | down) & (self._ring_dist2(torch.zeros_like(yc), yc, zc) <= r * r)
        hit_gate = hit_gate | (graze.any(1) & active)

        off = -(cfg.gate_depth / 2 + r)
        yb, zb = self._at_plane(X[..., 1], Y[..., 1], Z[..., 1], off)
        back_out = (X[:, :-1, 1] >= off) & (X[:, 1:, 1] < off) & (torch.maximum(yb.abs(), zb.abs()) < inner)
        backwards = (first & ev_back).any(1) | (back_out.any(1) & has_prev)
        reach = (Y[..., 0].square() + Z[..., 0].square()) * lean[:, None, 0].square() < cfg.miss_lateral ** 2
        loop = has_prev & ((gp[:, 0] - gp[:, 1]).square().sum(-1) < cfg.loop_dist ** 2)
        over = torch.where(loop, cfg.loop_overshoot, cfg.miss_overshoot)[:, None]
        behind = ((X[..., 0] > over) & reach).any(1)
        # a loop into the gate beside the one just passed: through that one again instead is a miss
        yh, zh = self._at_plane(X[..., 1], Y[..., 1], Z[..., 1], 0.0)
        again = (X[:, :-1, 1] < 0) & (X[:, 1:, 1] >= 0) & (torch.maximum(yh.abs(), zh.abs()) < inner)
        behind = behind | (again.any(1) & loop & ((gp[:, 0] - gp[:, 1]).abs().sum(-1) > 0))
        # a power loop goes over the top: back across the plane beside or under the frame (a turn round the side) is a miss
        behind = behind | ((down & (zc < outer)).any(1) & loop)

        crashed = hit_gate | hit_cyl | hit_box | ground | oob
        passed = passed & ~crashed
        missed = (backwards | behind | (first & ev_miss).any(1)) & active & ~crashed & ~passed
        reason = torch.where(missed, torch.where(backwards, 7, 6), 0)
        for code, hit in ((5, oob), (4, ground), (3, hit_box), (2, hit_cyl), (1, hit_gate)):
            reason = torch.where(hit, code, reason)
        return dict(passed=passed, missed=missed, crashed=crashed, reason=reason)

    @staticmethod
    def _to_gate(p, gate_pos, cy, sy, ct, st):
        return to_gate(*(p - gate_pos).unbind(-1), cy, sy, ct, st)

    @staticmethod
    def _at_plane(X, Y, Z, x):
        """Y, Z where each segment meets the plane X = x (only meaningful where it does)."""
        dX = X[:, 1:] - X[:, :-1]
        t = ((x - X[:, :-1]) / torch.where(dX == 0, 1.0, dX)).clamp(0, 1)
        return Y[:, :-1] + t * (Y[:, 1:] - Y[:, :-1]), Z[:, :-1] + t * (Z[:, 1:] - Z[:, :-1])

    def _ring_dist2(self, x, y, z):
        inner, outer = self.cfg.gate_half, self.cfg.gate_half + self.cfg.gate_border
        ay, az = y.abs(), z.abs()
        dx = torch.relu(x.abs() - self.cfg.gate_depth / 2)
        oy, oz, hole = torch.relu(ay - outer), torch.relu(az - outer), torch.relu(inner - torch.maximum(ay, az))
        return dx * dx + oy * oy + oz * oz + hole * hole

    # ------------------------------------------------------------------ observation
    def goal(self):
        """Number of gates on each course (N,)."""
        return torch.full((self.num_envs,), 2, dtype=torch.long, device=self.device)

    def window(self, next_gate) -> CourseState:
        """The part of the course that the observation describes: here all of it."""
        return self.state

    def obstacle_obs(self, pos: torch.Tensor, st: CourseState | None = None) -> torch.Tensor:
        """(N,C+B,4), cylinders then boxes: world vector from pos to the closest surface point, then the signed
        distance from the point pos (the drone radius is NOT subtracted; negative inside). |vector| == |distance|.
        Cylinders have no bottom face (they stand on the ground). Off: vector (far,0,0), distance far."""
        st, p = st or self.state, pos[:, None]
        # cylinders
        e = p[..., :2] - st.cyl_xy
        rho = e.norm(dim=-1)
        ux = torch.where(rho > 1e-6, e[..., 0] / rho.clamp(min=1e-6), 1.0)
        uy = torch.where(rho > 1e-6, e[..., 1] / rho.clamp(min=1e-6), 0.0)
        dr, dz = rho - st.cyl_r, p[..., 2] - st.cyl_h
        mx = torch.maximum(dr, dz)
        inside = mx < 0
        mr = torch.where(inside, torch.where(dr >= dz, dr, 0.0), torch.relu(dr))
        mz = torch.where(inside, torch.where(dr >= dz, 0.0, dz), torch.relu(dz))
        sd = torch.where(inside, mx, torch.sqrt(mr * mr + mz * mz))
        cyl = torch.stack((-mr * ux, -mr * uy, -mz, sd), -1)
        # boxes
        rel = p - st.box_pos
        c, s = torch.cos(st.box_yaw), torch.sin(st.box_yaw)
        loc = torch.stack((rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s, rel[..., 2]), -1)
        q = loc.abs() - st.box_half
        mx = q.amax(-1)
        inside = mx < 0
        is_x = q[..., 0] >= mx
        is_y = ~is_x & (q[..., 1] >= mx)
        face = torch.stack((is_x, is_y, ~(is_x | is_y)), -1)
        mv = torch.where(inside[..., None], q * face, torch.relu(q))
        v = -torch.where(loc < 0, -1.0, 1.0) * mv
        sd = torch.where(inside, mx, mv.norm(dim=-1))
        box = torch.stack((v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2], sd), -1)

        out = torch.cat((cyl, box), 1)
        on = torch.cat((st.cyl_on, st.box_on), 1)[..., None]
        return torch.where(on, out, self._far)
