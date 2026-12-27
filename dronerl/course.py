"""Vectorised two-gate race course: layouts, gate checks, swept collisions, obstacle observations.

Gate rule (see ``Course.check``)
--------------------------------
Coordinates are in the gate frame (x = required pass direction). A crossing is a path segment going
from x < 0 to x >= 0, so a point resting exactly on the plane is already "through" and each physical
crossing is seen exactly once, even when split over two steps. For the gate indexed by ``next_gate``:

* PASS: + crossing with |y| and |z| < gate_half - drone_radius at the exact segment/plane intersection.
* MISS, MISSED_GATE:
    - + crossing that is not a pass, within ``miss_lateral`` metres sideways of the gate (any height), or
    - being more than ``miss_overshoot`` metres behind the plane anywhere (no lateral limit).
  The plane of a yawed gate sweeps across the legitimate approach area far to the side, so a distant
  crossing alone is not a miss: the drone may still loop round in front. It becomes one once the drone
  is clearly behind the gate. This also catches flying to gate 2 without having passed gate 1.
* MISS, BACKWARDS:
    - crossing the next gate's plane + to - inside its opening, or
    - leaving completely (sphere clear of the frame depth) backwards through the opening of the gate that
      was just passed. This uses a plane further back than the pass plane, so jitter in a gate is harmless.
* POWER LOOP (tracks with loops, TrackCfg.loop_share or a layout listing a gate twice in a row): when the next gate stands where
  the gate just passed stands (the same gate, second visit), the drone has to go past the plane and loop up and over the top.
  "Behind" then counts only beyond ``loop_overshoot``, and crossing the plane backwards anywhere lower than the top of the
  frame (a turn round the side or underneath) is a miss (MISSED_GATE); backwards through the opening stays BACKWARDS. The second
  pass is an ordinary pass. (Rule idea from branch worktree-agent-ae212113065ec7e23, there for gates within loop_dist.)
* MOVING GATES (long tracks with sliding gates, TrackCfg.mg_share; MovingTrackState.gate_mv): every rule above is applied to the
  path relative to the gate, p(t) - c(t), with the gate's centre c taken at the time of every path vertex (and every sweep sample
  for frame contact). The crossing, the opening test and the frame contact therefore use the gate's position at the moment of the
  crossing, as for a plane that moves with the gate (exact for the piecewise-linear relative path; the sinusoid bends by at most
  a w^2 dt^2 / 8, ~5 um, within a 2 ms substep). Gates slide without turning, so the gate frame axes are unchanged.
* After both gates are passed (next_gate == 2) only crashes are reported.

Crossover mode (``cfg.wrong_gate``; tracks switch it on with gate pairs or decoys, dronerl/companions.py):
* WRONG_GATE: crossing the plane of any gate other than the next one with the whole sphere inside its opening (the pass
  geometry), in either direction, ends the flight as a miss with reason WRONG_GATE. A backwards crossing of the gate just
  passed stays BACKWARDS; a gate standing where the next gate stands (a repeated gate) is never wrong.
* Partner exemption: when the gate just passed is the next gate's partner (a crossover pair whose later gate is the very
  next one, so the two stand side by side), the drone leaves the partner beside or beyond the next gate's plane and has to
  loop back to it. For that gate only, crossing its plane outside the opening and being behind it are not misses; going
  through it backwards still is, and RaceEnv bounds the loop with a per-gate time limit (EnvCfg.gate_time). Every other
  gate keeps the rules above unchanged, so a drone that skirts past the true next gate still fails.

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
    WRONG_GATE = 8      # miss (crossover mode): flew through a gate that is not the next one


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
    gate_pitch: torch.Tensor = None   # (N,G) tilted gates (to_gate): pitch of the pass direction, rad, + = flown upwards. None = 0
    gate_roll: torch.Tensor = None    # (N,G) ... and roll of the opening about the pass direction, rad. None = 0

    def __post_init__(self):
        if self.gate_pitch is None:
            self.gate_pitch = torch.zeros_like(self.gate_yaw)
        if self.gate_roll is None:
            self.gate_roll = torch.zeros_like(self.gate_yaw)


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
    numbers: bool = False        # renderer only: gate i shows the number i+1 on a sign and has rainbow colour i % 7 (render.number_mask)
    # miss rule
    miss_lateral: float = 3.0
    miss_overshoot: float = 2.0
    loop_overshoot: float = 12.0 # power loops: "behind" counts only this far past the plane of a gate flown again (loop)
    wrong_gate: bool = False     # crossover mode (module docstring): WRONG_GATE rule and the partner exemption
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


def to_gate(dx, dy, dz, cy, sy, cp=None, sp=None, cr=None, sr=None):
    """World offset (dx, dy, dz) from a gate centre -> gate frame (X, Y, Z). The one convention for every user of tilted gates
    (checks, observations, renderer): yaw y about world z, then pitch p about the gate's horizontal left axis, then roll r about
    the pass direction. World axes of the gate frame:
        x (pass direction) = (cos p cos y, cos p sin y, sin p)            p > 0: the gate is flown through climbing
        y0 = (-sin y, cos y, 0),  z0 = (-sin p cos y, -sin p sin y, cos p)  (left and top edge before the roll)
        y (left edge)     = cos r y0 + sin r z0,   z (top edge) = cos r z0 - sin r y0
    cp..sr None (untilted courses): the yaw-only frame of the original code, with no extra operations."""
    x, y = dx * cy + dy * sy, dy * cy - dx * sy
    if cp is None:
        return x, y, dz
    x, z = x * cp + dz * sp, dz * cp - x * sp
    return x, y * cr + z * sr, z * cr - y * sr


def gate_axes(yaw, pitch, roll):
    """World pass direction x, left edge y and top edge z (...,3) of gates (to_gate)."""
    cy, sy, cp, sp, cr, sr = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    zero = torch.zeros_like(cy)
    x = torch.stack((cp * cy, cp * sy, sp), -1)
    y0, z0 = torch.stack((-sy, cy, zero), -1), torch.stack((-sp * cy, -sp * sy, cp), -1)
    return x, cr[..., None] * y0 + sr[..., None] * z0, cr[..., None] * z0 - sr[..., None] * y0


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
        g, h, active, has_prev = next_gate.clamp(max=1), (next_gate - 1).clamp(min=0), next_gate < 2, next_gate == 1
        wrong = None
        if self.cfg.wrong_gate:
            col = torch.arange(2, device=self.device).expand(len(next_gate), 2)
            wrong = (col, col != next_gate[:, None], (col == h[:, None]) & has_prev[:, None])
        return self._check(path, self.state, g, h, active, has_prev, wrong=wrong)

    def _check(self, path, st, g, h, active, has_prev, motion=None, wrong=None, exempt=None, tilt=False, loops=False, gmotion=None):
        """g, h: indices into st of the next gate and the one before it. active: gates remain. has_prev: h may be left backwards.
        wrong (crossover mode): (idx (N,W) gates of st to test for WRONG_GATE, ok (N,W) which of them count, prev (N,W) which is
        the gate just passed, whose backwards crossing is BACKWARDS instead). exempt (N,): partner exemption (module docstring).
        motion: None (obstacles stand still), or tau (M,) -> plan-view centres of st's cylinders (N,M,C,2) and centres of its boxes
        (N,M,B,3) at the times of the M sweep samples, tau running from 0 at path[:, 0] to 1 at path[:, -1].
        gmotion: None (gates stand still), or tau (M,) -> centres of st's gates (N,M,G,3) at those times (MOVING GATES).
        tilt: gates have pitch and roll (st.gate_pitch, st.gate_roll; to_gate). False: the yaw-only code, bit-identical to before.
        loops: courses may list a gate twice in a row (power loop; POWER LOOP in the module docstring). False: code as before."""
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
        cg, sg = torch.cos(st.gate_yaw), torch.sin(st.gate_yaw)
        trig = (cg, sg) + ((st.gate_pitch.cos(), st.gate_pitch.sin(), st.gate_roll.cos(), st.gate_roll.sin()) if tilt else ())
        M = pts.shape[1]
        gpos = st.gate_pos[:, None] if gmotion is None else gmotion(torch.arange(M, device=pts.device, dtype=pts.dtype) / (M - 1))
        ring = self._ring_dist2(*self._to_gate(pts, gpos, *[c[:, None] for c in trig]))
        hit_gate = _any(ring <= r * r)

        # ---- obstacles and arena
        if motion is None:
            cxy, bpos = st.cyl_xy[:, None], st.box_pos[:, None]
        else:                                                                     # sample m lies at time m / (M - 1) of the step
            cxy, bpos = motion(torch.arange(M, device=pts.device, dtype=pts.dtype) / (M - 1))
        rho = (pts[..., :2] - cxy).norm(dim=-1)
        a = torch.relu(rho - st.cyl_r[:, None])
        b = torch.relu(pts[..., 2] - st.cyl_h[:, None])
        hit_cyl = _any((a * a + b * b <= r * r) & st.cyl_on[:, None])
        rel = pts - bpos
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
        tg = [c.gather(1, idx) for c in trig]
        if gmotion is None:
            gpk = gp[:, None]
        else:                                   # the two gates' centres at the times of the path vertices (N,K,2,3)
            gk = gmotion(torch.arange(K, device=path.device, dtype=path.dtype) / (K - 1))
            gpk = gk.gather(2, idx[:, None, :, None].expand(-1, K, -1, 3))
        X, Y, Z = self._to_gate(path[:, :, None], gpk, *[c[:, None] for c in tg])

        x0, x1 = X[:, :-1, 0], X[:, 1:, 0]
        up, down = (x0 < 0) & (x1 >= 0), (x0 >= 0) & (x1 < 0)
        yc, zc = self._at_plane(X[..., 0], Y[..., 0], Z[..., 0], 0.0)
        m = torch.maximum(yc.abs(), zc.abs())
        ev_pass = up & (m < inner - r)
        if tilt:        # miss limits on the horizontal offset: sideways (y0 = y before the roll) and |sin pitch| x up the plane
            sp0, cr0, sr0 = tg[3][:, None, 0], tg[4][:, None, 0], tg[5][:, None, 0]
            y0, z0 = yc * cr0 - zc * sr0, zc * cr0 + yc * sr0
            ev_miss = up & ~ev_pass & (y0.abs() < cfg.miss_lateral) & ((z0 * sp0).abs() < cfg.miss_lateral)
        else:
            ev_miss = up & ~ev_pass & (yc.abs() < cfg.miss_lateral)
        if exempt is not None:
            ev_miss = ev_miss & ~exempt[:, None]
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
        if tilt:        # behind the plane counts within miss_lateral (horizontally) of the gate, as for the crossing above
            reach = (Y[..., 0].square() + Z[..., 0].square()) * tg[3][:, None, 0].square() < cfg.miss_lateral ** 2
            behind = ((X[..., 0] > cfg.miss_overshoot) & reach).any(1)
        else:
            behind = (X[..., 0] > cfg.miss_overshoot).any(1)
        if exempt is not None:
            behind = behind & ~exempt
        if loops:       # power loop: the next gate is the one just passed (same place); it is reached over the top
            again = has_prev & ((gp[:, 0] - gp[:, 1]).abs().amax(-1) < 0.05)
            far = (X[..., 0] > cfg.loop_overshoot).any(1)
            side = (down & (zc < outer)).any(1)          # back across the plane lower than the top of the frame: not a loop
            behind = torch.where(again, far | side, behind)

        wrong_gate = torch.zeros_like(backwards)
        if wrong is not None:
            widx, wok, wprev = wrong
            gw = st.gate_pos.gather(1, widx[..., None].expand(-1, -1, 3))
            Xw, Yw, Zw = self._to_gate(path[:, :, None], gw[:, None], *[c.gather(1, widx)[:, None] for c in trig])
            a0, a1 = Xw[:, :-1], Xw[:, 1:]
            yw, zw = self._at_plane(Xw, Yw, Zw, 0.0)
            inside = torch.maximum(yw.abs(), zw.abs()) < inner - r
            ev = (((a0 < 0) & (a1 >= 0)) | ((a0 >= 0) & (a1 < 0) & ~wprev[:, None])) & inside & wok[:, None]
            wrong_gate = ev.flatten(1).any(1) & active

        crashed = hit_gate | hit_cyl | hit_box | ground | oob
        passed = passed & ~crashed & ~wrong_gate
        missed = (wrong_gate | ((backwards | behind | (first & ev_miss).any(1)) & ~passed)) & active & ~crashed
        reason = torch.where(missed, torch.where(wrong_gate, 8, torch.where(backwards, 7, 6)), 0)
        for code, hit in ((5, oob), (4, ground), (3, hit_box), (2, hit_cyl), (1, hit_gate)):
            reason = torch.where(hit, code, reason)
        return dict(passed=passed, missed=missed, crashed=crashed, reason=reason)

    @staticmethod
    def _to_gate(p, gate_pos, *trig):
        """trig: cos yaw, sin yaw, then for tilted gates cos/sin pitch and cos/sin roll (to_gate)."""
        return to_gate(*(p - gate_pos).unbind(-1), *trig)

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
