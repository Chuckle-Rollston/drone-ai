"""Course generator 2 (TrackCfg.gen = 1) and moving obstacles (TrackCfg.move_share > 0).

Generator 2 makes long courses that look more like FPV race tracks than the original sampler (track.Track._sample_chunk),
without copying any real track. The original stays the default, untouched.

* Shape. Legs come from a plan of elements: straights (18-30 m, turns under 10 deg), sweepers (20-70 deg), S-bends (two
  opposite turns of 25-55 deg on 10-14 m legs) and hairpins (two turns of 65-80 deg the same way round a 8.5-10.5 m connector,
  140-160 deg in all; their share grows with difficulty). Turns go both ways. Each leg first tries its planned turn and length
  (with a little jitter) and, where that does not fit the arena or comes within leg_clear of an earlier leg, falls back to the
  original random turns, so every course stays legal.
* Heights. Gates from gen_gate_z (1.0-5.5 m at difficulty 1); each leg is flat, a climb or a dive of 1-3 m, at most 25 % slope.
* Obstacles. Each course has a density class drawn from density_mix: none, sparse, normal, dense (density_fill is the chance
  that a slot is used). Slots per leg are leg_cyl / leg_box (5 / 2 recommended, as the dense courses). Placement rules are
  the original ones (min_gap between obstacles, gate frames and corridors clear, other legs 1.7 m clear). Legs after the first
  get a pattern: random scatter, a chicane (three poles alternately either side of the straight line, forcing a slalom), a pole
  on the line (forcing a choice of side), or a gap (gaps.add_pairs: two poles 1.2-3 m apart about the line).
* Validation. Every layout is checked: the obstacle-aware shortest route (refpath.reference, the course's own margins) must
  exist on every leg, and no obstacle may stand in a gate's opening tube (the opening extended gate_clear metres either way,
  grown by the drone radius, at heights the opening spans). Rejected layouts are drawn again; Track keeps the count.

Moving obstacles (add_motion, any generator). On a move_share of the courses, a move_frac of the obstacles slide to and fro
along a straight plan-view segment, xy(t) = c + a sin(w t + phase), with peak speed a w in move_speed (0.2-1.0 m/s) and
amplitude a in move_amp (0.5-2.5 m). Each obstacle takes the largest of 8 random (amplitude, direction) candidates whose
whole swept segment keeps the static rules at every instant: inside the arena, start_clear from the start, 1.7 m from other
legs, corridor_half + radius from the gate corridors extended to move_keep (3 m) either side of each gate, clear of the gate
frames, and min_gap from every other obstacle's swept segment (segment-to-segment distance). So at any moment the course is a
legal static course and every gap is at least min_gap wide; where no candidate fits, the obstacle stands still.

Tilted gates (add_tilt, TrackCfg.tilt_share > 0; frame convention course.to_gate). On a tilt_share of the courses (generator 2
and the original sampler's share alike) each gate before the finish is tilted with chance tilt_gates: pitch and roll each uniform
in +-tilt_max_deg (test sets: tilt_fixed, exactly +-tilt_max_deg in pitch, roll or both). The finish stays upright, because the
targets beyond it continue along its pass direction (env._targets). A tilted gate is raised or lowered just enough that its frame
keeps the clearance an upright gate has from the ground (5 cm at the lowest gate height) and 0.3 m from the ceiling, and its
lead lines stay 0.5 m clear of both. tilt_ok
then rejects layouts where a tilted gate cannot be flown: a leg meeting the pass direction at more than tilt_incidence_deg, a lead
line (tilt_lead m straight along the pass direction either side of the gate) near the ground or ceiling, or a turn onto the lead
line that needs more than tilt_accel at tilt_speed. The opening tube of gate_tube_blocked tilts and rolls with the gate.

Why 0.2-1.0 m/s: the drone flies a leg in about 0.8 s at 15-20 m/s, so an obstacle moves up to ~0.8 m while it is crossed, about
the free width of the narrowest gap (0.86 m): enough to change the line, while the 2-6 m decision window (0.1-0.4 s) sees it
move at most ~0.4 m. Faster obstacles would make gaps a lottery; slower ones would be static in practice.
"""
from __future__ import annotations

import math

import torch

from .metal import cdist_min, library, masked_self_min, use_fused
from .track import MovingTrackState, TrackState, as_moving, dive_gates, dive_legs, loop_legs, motion_at, per_leg, pl3_legs

DENSITY = ("none", "sparse", "normal", "dense")
ELEMENTS = ("straight", "sweeper", "s-bend", "hairpin")
PATTERNS = ("scatter", "chicane", "pole", "gap")


# ------------------------------------------------------------------ geometry helpers
def point_seg(p, a, b):
    """Distance from points p to segments a-b (all (..., 2), broadcast)."""
    d = b - a
    t = (((p - a) * d).sum(-1) / d.square().sum(-1).clamp(min=1e-12)).clamp(0, 1)
    return (p - (a + t[..., None] * d)).norm(dim=-1)


def seg_seg(a0, a1, b0, b1):
    """Distance between segments a0-a1 and b0-b1 in the plane (all (..., 2), broadcast); 0 where they cross."""
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    da, db = a1 - a0, b1 - b0
    d1, d2 = cross(da, b0 - a0), cross(da, b1 - a0)
    d3, d4 = cross(db, a0 - b0), cross(db, a1 - b0)
    hit = (d1 * d2 < 0) & (d3 * d4 < 0)
    m = torch.minimum(torch.minimum(point_seg(a0, b0, b1), point_seg(a1, b0, b1)),
                      torch.minimum(point_seg(b0, a0, a1), point_seg(b1, a0, a1)))
    return torch.where(hit, torch.zeros_like(m), m)


# ------------------------------------------------------------------ course shape
def _plan(N, G, d, rand):
    """Planned turn (rad, at the gate before the leg), length (m) and element of every leg (N,G). Leg 0 is the run-up."""
    dev = d.device
    turn, L = torch.zeros(N, G, device=dev), torch.full((N, G), 15.0, device=dev)
    kind = torch.zeros(N, G, dtype=torch.long, device=dev)
    pend = torch.zeros(N, dtype=torch.bool, device=dev)
    pt, pL, pk = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, dtype=torch.long, device=dev)
    r = lambda x: x * (math.pi / 180)
    for k in range(1, G):
        u = rand(7)
        e = torch.where(u[:, 0] < 0.22, 0, torch.where(u[:, 0] < 0.57, 1, torch.where(u[:, 0] < 0.80, 2, 3)))
        e = torch.where((e == 3) & (u[:, 6] > d), 1, e)                     # hairpins come with difficulty
        sign = torch.where(u[:, 1] < 0.5, -1.0, 1.0)
        scale = 0.4 + 0.6 * d
        t_new = torch.stack((
            r(10) * (2 * u[:, 2] - 1),                                      # straight
            sign * r(20 + 50 * u[:, 2]) * scale,                            # sweeper
            sign * r(25 + 30 * u[:, 2]) * scale,                            # S-bend, first half
            sign * r(65 + 15 * u[:, 2])), 1).gather(1, e[:, None])[:, 0]    # hairpin, first half
        L_new = torch.stack((18 + 12 * u[:, 3], 12 + 6 * u[:, 3], 10 + 4 * u[:, 3], 8.5 + 2 * u[:, 3]), 1).gather(1, e[:, None])[:, 0]
        # second halves, used on the next leg
        nt = torch.where(e == 2, -t_new * (0.8 + 0.4 * u[:, 4]), torch.where(e == 3, sign * r(65 + 15 * u[:, 4]), 0.0))
        nL = torch.where(e == 2, 10 + 4 * u[:, 5], 12 + 6 * u[:, 5])
        turn[:, k] = torch.where(pend, pt, t_new)
        L[:, k] = torch.where(pend, pL, L_new)
        kind[:, k] = torch.where(pend, pk, e)
        new_pend = ~pend & (e >= 2)
        pt, pL, pk = torch.where(new_pend, nt, pt), torch.where(new_pend, nL, pL), torch.where(new_pend, e, pk)
        pend = new_pend
    return turn, L, kind


_ROUTE_SRC = """
// One route attempt of coursegen._route per course, one 32-thread SIMD group per course, the same operations in the same
// order as the PyTorch loop: per leg, the first legal try (inside the arena box, and leg_clear from every earlier leg's points
// with torch.cdist's matrix-multiply distance formula, as metal.cdist_min) is taken, try 0 when none is legal. All lanes
// compute the try (uniform control flow); the distance checks are split over the lanes. Later tries and the remaining
// distances of a failed try are skipped: they cannot change which try is first legal.
kernel void route(device float* pts [[buffer(0)]], device float* head [[buffer(1)]], device float* lohi [[buffer(2)]],
                  device bool* ok [[buffer(3)]], constant float* U [[buffer(4)]], constant float* turn [[buffer(5)]],
                  constant float* lmin [[buffer(6)]], constant float* lmax [[buffer(7)]], constant float* pturn [[buffer(8)]],
                  constant float* pL [[buffer(9)]], constant long* ngates [[buffer(10)]], constant float* tt [[buffer(11)]],
                  constant float* fpar [[buffer(12)]], constant int* ipar [[buffer(13)]],
                  uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const int N = ipar[0], T = ipar[2], n_plan = ipar[3];
    const int n = gid;
    if (n >= N) return;                                   // whole group: uniform
    threadgroup float2 tp[G * P];                         // this course's leg points
    const float room0 = fpar[0], room1 = fpar[1], clear = fpar[2], two_pi = fpar[3], rad4 = fpar[4];
    float px = 0.0f, py = 0.0f, lox = 0.0f, loy = 0.0f, hix = 0.0f, hiy = 0.0f, hprev = 0.0f;
    bool good = true;
    const long ng = ngates[n];
    float nx[P], ny[P], bx[P], by[P];
    for (int k = 0; k < G; ++k) {
        int j = -1;
        float hj = 0.0f, h0 = 0.0f;
        for (int i = 0; i < T; ++i) {
            const float u0 = U[((k * N + n) * T + i) * 2], u1 = U[((k * N + n) * T + i) * 2 + 1];
            float h, L;
            if (k == 0) {
                h = two_pi * u0;
                L = 6.5f + 3.0f * u1;
            } else if (i < n_plan) {
                h = (hprev + pturn[n * G + k]) + rad4 * (2.0f * u0 - 1.0f);
                L = pL[n * G + k] * (0.9f + 0.2f * u1);
            } else {
                h = hprev + turn[n] * (2.0f * u0 - 1.0f);
                L = lmin[n] + (lmax[n] - lmin[n]) * u1;
            }
            const float sx = L * cos(h), sy = L * sin(h);
            for (int q = 0; q < P; ++q) { nx[q] = px + tt[q] * sx; ny[q] = py + tt[q] * sy; }
            if (i == 0) { h0 = h; for (int q = 0; q < P; ++q) { bx[q] = nx[q]; by[q] = ny[q]; } }
            const float ex = nx[P - 1], ey = ny[P - 1];
            bool legal = (max(hix, ex) - min(lox, ex) <= room0) && (max(hiy, ey) - min(loy, ey) <= room1);
            if (legal && k >= 2) {
                const int K = (k - 1) * P;
                bool bad = false;
                for (int w = lane; w < P * K && !bad; w += 32) {
                    const int q = w / K, m = w % K;
                    const float xn = nx[q] * nx[q] + ny[q] * ny[q], ax = -2.0f * nx[q], ay = -2.0f * ny[q];
                    const float2 o = tp[m];
                    const float yn = o.x * o.x + o.y * o.y;
                    float acc = fma(ay, o.y, ax * o.x);
                    acc = fma(xn, 1.0f, acc);
                    acc = fma(1.0f, yn, acc);
                    bad = !(sqrt(max(acc, 0.0f)) >= clear);
                }
                legal = !simd_any(bad);
            }
            if (legal) {
                j = i; hj = h;
                for (int q = 0; q < P; ++q) { bx[q] = nx[q]; by[q] = ny[q]; }
                break;
            }
        }
        const bool used = k < ng;
        if (j < 0) { hj = h0; if (used) good = false; }     // none legal: try 0 (its points are in bx, by)
        for (int q = 0; q < P; ++q) tp[k * P + q] = float2(bx[q], by[q]);   // every lane writes the same values
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float ex = bx[P - 1], ey = by[P - 1];
        if (used) { lox = min(lox, ex); loy = min(loy, ey); hix = max(hix, ex); hiy = max(hiy, ey); }
        if (lane == 0) head[n * G + k] = hj;
        hprev = hj; px = ex; py = ey;
    }
    for (int w = lane; w < G * P; w += 32) { pts[(n * G * P + w) * 2] = tp[w].x; pts[(n * G * P + w) * 2 + 1] = tp[w].y; }
    if (lane == 0) { lohi[n * 4] = lox; lohi[n * 4 + 1] = loy; lohi[n * 4 + 2] = hix; lohi[n * 4 + 3] = hiy; ok[n] = good; }
}
"""


def _route_metal(tr, d, n_gates, plan, tries, n_plan):
    """_route as one Metal kernel (draws made by torch first, in the same order); bit-identical results."""
    cfg, N, G, P, dev = tr.cfg, d.shape[0], tr.G, tr.LEG_POINTS, tr.device
    U = torch.stack([torch.rand(N, tries, 2, generator=tr.gen, device=dev) for _ in range(G)])
    lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)
    t = (torch.arange(P, device=dev) / (P - 1)).contiguous()
    room = (tr._hi - tr._lo)[:2] - 24
    turn_any = torch.deg2rad(torch.maximum(lerp(cfg.turn_deg)[:, None], (6.0 * (n_gates[:, None] - 10)).clamp(0, 70)))[:, 0]
    pturn, pL, _ = plan
    pts = torch.empty(N, G, P, 2, device=dev)
    head = torch.empty(N, G, device=dev)
    lohi = torch.empty(N, 4, device=dev)
    ok = torch.empty(N, dtype=torch.bool, device=dev)
    fpar = torch.cat([room.float(), torch.tensor([cfg.leg_clear, 2 * math.pi, math.radians(4)], device=dev)])
    ipar = torch.tensor([N, G, tries, n_plan], dtype=torch.int32, device=dev)
    lib = library(f"route{P}_{G}", f"#define P {P}\n#define G {G}\n" + _ROUTE_SRC)
    lib.route(pts, head, lohi, ok, U, turn_any.contiguous(), lerp(cfg.leg_min).contiguous(), lerp(cfg.leg_max).contiguous(),
              pturn.contiguous().float(), pL.contiguous().float(), n_gates.long().contiguous(), t, fpar, ipar, threads=N * 32, group_size=32)
    lo, hi = lohi[:, :2], lohi[:, 2:]
    p = torch.cat([torch.zeros(N, 1, 2, device=dev), pts[:, :, -1]], 1)
    off = ((tr._lo + tr._hi)[:2] / 2 - (lo + hi) / 2)[:, None]
    return ok, dict(p=p + off, head=head, pts=pts + off[:, None])


def _route(tr, d, n_gates, plan, tries=12, n_plan=6):
    """As Track._route, but leg k first tries its planned turn and length (tries 0-5, jittered), then the original random ones."""
    cfg, N, G, P, dev = tr.cfg, d.shape[0], tr.G, tr.LEG_POINTS, tr.device
    fused = use_fused(dev)
    if fused:
        return _route_metal(tr, d, n_gates, plan, tries, n_plan)
    rand = lambda *s: torch.rand(N, *s, generator=tr.gen, device=dev)
    lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)[:, None]
    t = (torch.arange(P, device=dev) / (P - 1)).view(-1, 1)
    room = (tr._hi - tr._lo)[:2] - 24
    turn_any = torch.deg2rad(torch.maximum(lerp(cfg.turn_deg), (6.0 * (n_gates[:, None] - 10)).clamp(0, 70)))
    w = torch.arange(tries, 0, -1, device=dev, dtype=torch.float32)
    planned = torch.arange(tries, device=dev) < n_plan
    p, head = [torch.zeros(N, 2, device=dev)], []
    pts = torch.zeros(N, G, P, 2, device=dev)
    lo = hi = p[0]
    ok = torch.ones(N, dtype=torch.bool, device=dev)
    pturn, pL, _ = plan
    for k in range(G):
        u = rand(tries, 2)
        if k == 0:
            h, L = 2 * math.pi * u[..., 0], 6.5 + 3 * u[..., 1]
        else:
            h_rand = head[-1][:, None] + turn_any * (2 * u[..., 0] - 1)
            L_rand = lerp(cfg.leg_min) + (lerp(cfg.leg_max) - lerp(cfg.leg_min)) * u[..., 1]
            h_plan = head[-1][:, None] + pturn[:, k, None] + math.radians(4) * (2 * u[..., 0] - 1)
            L_plan = pL[:, k, None] * (0.9 + 0.2 * u[..., 1])
            h, L = torch.where(planned, h_plan, h_rand), torch.where(planned, L_plan, L_rand)
        step = L[..., None] * torch.stack((h.cos(), h.sin()), -1)
        new = p[-1][:, None, None] + t * step[:, :, None]
        nlo, nhi = torch.minimum(lo[:, None], new[:, :, -1]), torch.maximum(hi[:, None], new[:, :, -1])
        legal = (nhi - nlo <= room).all(-1)
        if k >= 2:
            if fused:                   # one Metal kernel, bit-identical (metal.cdist_min)
                gap = cdist_min(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2), P, (k - 1) * P)[..., 0]
            else:
                gap = torch.cdist(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2)).view(N, tries, -1).amin(-1)
            legal &= gap >= cfg.leg_clear
        j = (legal * w).argmax(1)
        take = lambda x: x[torch.arange(N, device=dev), j]
        used = k < n_gates
        ok &= take(legal) | ~used
        pts[:, k] = take(new)
        lo, hi = torch.where(used[:, None], take(nlo), lo), torch.where(used[:, None], take(nhi), hi)
        head.append(take(h))
        p.append(pts[:, k, -1])
    p, head = torch.stack(p, 1), torch.stack(head, 1)
    off = ((tr._lo + tr._hi)[:2] / 2 - (lo + hi) / 2)[:, None]
    return ok, dict(p=p + off, head=head, pts=pts + off[:, None])


def _heights(p, d, rand, cfg):
    """Gate heights (N,G): first gate 1.3-2.5 m, then per leg flat (+-0.4 m), a climb or a dive of 1-3 m, slope <= 25 %."""
    N, G = p.shape[0], p.shape[1] - 1
    L = (p[:, 1:] - p[:, :-1]).norm(dim=-1)
    zlo, zhi = cfg.gen_gate_z
    top = 2.5 + (zhi - 2.5) * d
    u = rand(G, 3)
    z = [1.3 + 1.2 * u[:, 0, 0]]
    for k in range(1, G):
        mode = u[:, k, 0]
        dz = torch.where(mode < 0.4, 0.4 * (2 * u[:, k, 1] - 1), (1 + 2 * u[:, k, 1]) * torch.where(mode < 0.7, 1.0, -1.0))
        dz = dz.clamp(-0.25 * L[:, k], 0.25 * L[:, k])
        z.append(torch.minimum((z[-1] + dz).clamp(min=zlo), top))
    return torch.stack(z, 1)


# ------------------------------------------------------------------ one chunk
def _chunk(tr, d):
    cfg, N, G, dev = tr.cfg, d.shape[0], tr.G, tr.device
    rand = lambda *s: torch.rand(N, *s, generator=tr.gen, device=dev)
    if cfg.fixed_gates:
        n = torch.full((N,), G, device=dev)
    else:
        room = max(2 if cfg.pl3_room else 0, 2 * int(max(cfg.mloop_loops)) if getattr(cfg, "mloop_room", False) else 0)
        hi = cfg.max_gates - room - (1 if getattr(cfg, "split_room", False) else 0) - (1 if getattr(cfg, "hp_room", False) else 0) \
            - (4 if getattr(cfg, "ldl_room", False) else 0)                         # ldl_room: four for the loop-de-loop's new gates
        # pl3_room: two columns stay free for the three-gate loop's new gates (mloop_room: 2 per loop); split_room: one more for the
        # split-S's lower gate; hp_room: one for the hairpin's gate
        ho = min(hi, cfg.gates_hi) if getattr(cfg, "gates_hi", 0) else hi
        n = cfg.min_gates + (rand() * (1 + d * (ho - cfg.min_gates))).long().clamp(max=ho - cfg.min_gates)
        if getattr(cfg, "long_share", 0) > 0:   # long tracks: a share of the courses draws long_gates base gates (at any difficulty)
            ul = rand(2)
            lo_l, hi_l = min(int(cfg.long_gates[0]), hi), min(int(cfg.long_gates[1]), hi)
            nl = lo_l + (ul[:, 1] * (hi_l - lo_l + 1)).long().clamp(max=hi_l - lo_l)
            n = torch.where(ul[:, 0] < cfg.long_share, nl, n)
    plan = _plan(N, G, d, rand)
    ok, r = _route(tr, d, n, plan)
    for i in range(200):
        if bool(ok.all()):
            break
        if i == 20 or i == 40:              # a plan that does not fit the arena: draw another, then fly random legs only
            plan = _plan(N, G, d, rand)
        ok2, r2 = _route(tr, d, n, plan, n_plan=6 if i < 60 else 0)
        take = ok2 & ~ok
        r = {k: torch.where(take.view(-1, *[1] * (v.dim() - 1)), r2[k], v) for k, v in r.items()}
        ok = ok | ok2
    else:
        raise RuntimeError("no legal layout; enlarge the arena or soften the turns")
    p, head = r["p"], r["head"]
    k = torch.arange(G, device=dev)[None]
    on = k < n[:, None]
    last = k == n[:, None] - 1
    nxt = torch.cat((head[:, 1:], head[:, -1:]), 1)
    gate_yaw = torch.where(last, head, (head + nxt) / 2) + torch.deg2rad(cfg.yaw_jitter_deg[0] + (cfg.yaw_jitter_deg[1] - cfg.yaw_jitter_deg[0]) * d)[:, None] * (2 * rand(G) - 1)
    gate_pos = torch.cat((p[:, 1:], _heights(p, d, rand, cfg)[..., None]), -1)

    # density class and per-leg pattern
    mix = torch.tensor(cfg.density_mix, device=dev).cumsum(0)
    dens = (rand()[:, None] > mix[None, :-1] / mix[-1]).sum(1)                      # (N,) 0..3
    fill = torch.tensor(cfg.density_fill, device=dev)[dens] * d
    up = rand(G)
    pat = torch.where(up < 0.55, 0, torch.where(up < 0.70, 1, torch.where(up < 0.85, 2, 3)))
    pat = torch.where((k >= 1) & (dens[:, None] > 0) & on & (rand(G) < d[:, None]), pat, 0)   # (N,G); none at difficulty 0

    C, B = cfg.leg_cyl, cfg.leg_box
    L = B + C
    S = L * G
    sl = torch.arange(S, device=dev)
    leg, j_in = sl // L, sl % L
    is_box = j_in < B
    a = rand(S, 5)
    cyl_r, cyl_h = 0.15 + 0.25 * a[..., 0], 2.5 + 5.0 * a[..., 1]
    ground = a[..., 3] < 0.5
    hz = torch.where(ground, 0.6 + 1.4 * a[..., 2], 0.25 + 0.5 * a[..., 2])
    bz = torch.where(ground, hz, hz + cfg.min_gap + 0.1 + 2.2 * a[..., 4])
    half = torch.stack((0.15 + 0.35 * a[..., 0], 0.25 + 0.45 * a[..., 1], hz), -1)
    R = torch.where(is_box, half[..., :2].norm(dim=-1), cyl_r)
    T = cfg.num_candidates
    c = rand(S, T, 3)
    A, D = p[:, leg], p[:, leg + 1] - p[:, leg]
    nrm = torch.stack((-D[..., 1], D[..., 0]), -1) / D.norm(dim=-1, keepdim=True)
    along = 0.22 + 0.56 * c[..., 0]
    lat = 3.4 * (c[..., 1] + c[..., 2] - 1)
    # patterns replace the first candidate of the leg's first cylinder slots (they still have to pass every rule)
    ci = j_in - B                                                                   # cylinder number within the leg
    lp = pat[:, leg]                                                                # (N,S)
    s_ch = 0.5 + 0.7 * rand(G)[:, leg]
    chic = (lp == 1) & (ci >= 0) & (ci < 3)
    pole = (lp == 2) & (ci == 0)
    a_pat = torch.where(chic, 0.3 + 0.2 * ci.clamp(min=0).float(), 0.4 + 0.2 * rand(S))
    l_pat = torch.where(chic, s_ch * torch.where(ci % 2 == 0, 1.0, -1.0) * torch.where(rand(G)[:, leg] < 0.5, 1.0, -1.0),
                        0.25 * (2 * rand(S) - 1))
    forced = chic | pole
    first = torch.arange(T, device=dev) == 0
    along = torch.where(forced[..., None] & first, a_pat[..., None], along)
    lat = torch.where(forced[..., None] & first, l_pat[..., None], lat)
    P = A[:, :, None] + along[..., None] * D[:, :, None] + lat[..., None] * nrm[:, :, None]
    Re = R[..., None]
    legal = (P - p[:, None, None, 0]).norm(dim=-1) >= Re + cfg.start_clear
    frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
    cg, sg = gate_yaw.cos(), gate_yaw.sin()
    Q = P.flatten(1, 2)
    rq = Re.expand(-1, -1, T).flatten(1)
    rel = Q[:, :, None] - gate_pos[:, None, :, :2]
    gx, gy = rel[..., 0] * cg[:, None] + rel[..., 1] * sg[:, None], rel[..., 1] * cg[:, None] - rel[..., 0] * sg[:, None]
    over = torch.relu(gx.abs() - cfg.gate_clear)
    good = (over * over + gy * gy >= (rq[..., None] + cfg.corridor_half) ** 2) & (gx * gx + gy * gy >= (rq[..., None] + frame) ** 2)
    legal &= (good | ~on[:, None]).all(-1).view(N, S, T)
    dleg = (cdist_min(Q, r["pts"].flatten(1, 2), 1, r["pts"].shape[2]).view(N, S, T, G) if use_fused(dev) else
            torch.cdist(Q, r["pts"].flatten(1, 2)).view(N, S, T, G, -1).amin(-1))
    other = (leg[:, None] != k) & on[:, None]
    legal &= ((dleg >= Re[..., None] + 1.7) | ~other[:, :, None]).all(-1)
    want = ((rand(S) < fill[:, None]) | forced) & on[:, leg] & ((leg > 0) | (j_in == B)) & (dens[:, None] > 0)
    w = torch.arange(T, 0, -1, device=dev, dtype=torch.float32)
    xy, son = torch.zeros(N, S, 2, device=dev), torch.zeros(N, S, dtype=torch.bool, device=dev)
    for i in range(S):
        j0 = max(0, i - 3 * L)
        l = legal[:, i]
        if i:
            q = ((P[:, i, :, None] - xy[:, None, j0:i]) ** 2).sum(-1)
            l = l & ((q >= (R[:, i, None] + R[:, j0:i] + cfg.min_gap)[:, None] ** 2) | ~son[:, None, j0:i]).all(-1)
        best = (l * w).argmax(1)
        xy[:, i] = P[:, i].gather(1, best[:, None, None].expand(-1, 1, 2)).squeeze(1)
        son[:, i] = l.any(1) & want[:, i]
    b, cy = sl[is_box], sl[~is_box]
    gate_pos = torch.where(on[..., None], gate_pos, torch.tensor([0.0, 0.0, -500.0], device=dev))
    st = TrackState(
        gate_pos=gate_pos, gate_yaw=gate_yaw, cyl_xy=xy[:, cy], cyl_r=cyl_r[:, cy], cyl_h=cyl_h[:, cy], cyl_on=son[:, cy],
        box_pos=torch.cat((xy[:, b], bz[:, b, None]), -1), box_half=half[:, b], box_yaw=(rand(B * G) * 2 - 1) * math.pi, box_on=son[:, b],
        start_pos=torch.cat((p[:, 0] + 0.3 * (2 * rand(2) - 1), 1.25 + 0.25 * (2 * rand(1) - 1)), 1),
        start_yaw=head[:, 0] + 0.15 * (2 * rand() - 1), n_gates=n, gate_last=last.float())
    gl = pat == 3
    if bool(gl.any()):
        from .gaps import add_pairs
        u = rand(G, 4)
        st, _ = add_pairs(st, cfg, gl, cfg.min_gap + (3.0 - cfg.min_gap) * u[..., 0], 0.15 + 0.25 * u[..., 1],
                          0.35 + 0.3 * u[..., 2], 0.3 * (2 * u[..., 3] - 1))
    if cfg.move_share > 0:
        st = add_motion(st, cfg, tr.gen)
    info = dict(density=dens, elements=plan[2], patterns=pat)
    if cfg.old_share > 0:                       # part of the batch from the original sampler (Track._sample_chunk, incl. motion)
        old = rand() < cfg.old_share
        so = tr._sample_chunk(d)
        if type(so) is not type(st):
            from .track import as_moving
            st, so = as_moving(st), as_moving(so)
        m = lambda x: old.view(-1, *[1] * (x.dim() - 1))
        st = type(st)(**{k: torch.where(m(v), getattr(so, k), v) for k, v in vars(st).items()})
        info = dict(density=torch.where(old, -1, dens), elements=torch.where(old[:, None], -1, plan[2]), patterns=torch.where(old[:, None], -1, pat))
    if cfg.loop_share > 0:                      # drawn last (before tilt), so courses without loops are unchanged
        st = add_loop(st, cfg, tr.gen)
    if cfg.pl3_share > 0:                       # drawn after the loops, before tilt: courses without it are unchanged
        st = add_pl3(st, cfg, tr.gen)
    if getattr(cfg, "mloop_share", 0) > 0:      # after the three-gate loops (courses with one get no multi-loop), before the split-S
        st = add_mloop(st, cfg, tr.gen)
    if cfg.split_share > 0:                     # after the three-gate loops (courses with one get no split-S), before tilt
        st = add_split(st, cfg, tr.gen)
    if cfg.dive_share > 0:                      # after the split-S (courses with any element get no dive), before tilt
        st = add_dive(st, cfg, tr.gen)
    if getattr(cfg, "hp_share", 0) > 0:         # after the dive (courses with one get no hairpin), before tilt
        st = add_hairpin(st, cfg, tr.gen)
    if getattr(cfg, "ldl_share", 0) > 0:        # after every other element (it keeps clear of their gates), before tilt
        st = add_ldl(st, cfg, tr.gen)
    if getattr(cfg, "hg_share", 0) > 0:         # ordinary gates turned flat, before tilt (which skips them and their neighbours)
        st = add_hgate(st, cfg, tr.gen)
    if cfg.tilt_share > 0:                      # drawn last, so courses without tilt are unchanged
        st = add_tilt(st, cfg, tr.gen)
    if cfg.level_share > 0:                     # level courses replace a share of everything above (Track._level)
        st = tr._level(st, d)
    if getattr(cfg, "vmove_share", 0) > 0:      # motion that no builder may see: after everything else
        st = add_vmotion(st, cfg, tr.gen)
    if getattr(cfg, "mg_share", 0) > 0:
        st = add_gate_motion(st, cfg, tr.gen)
    return st, info


# ------------------------------------------------------------------ power loops
def loop_radius(cfg):
    """Smallest radius (m) of a circular power loop flown at constant speed loop_speed by a quad of thrust-to-weight loop_tw.
    Its thrust must give the centripetal v^2/r and hold up gravity; at the bottom of the circle the two add up, so
    v^2/r + g <= tw g, i.e. r >= v^2 / ((tw - 1) g). The pitch rate it needs is v / r (checked against loop_rate_ok)."""
    return cfg.loop_speed ** 2 / ((cfg.loop_tw - 1) * 9.81)


def loop_rate_ok(cfg, max_rate=12.0):
    """The reference loop's pitch rate v / r (rad/s) is within the rate limit (QuadParams max pitch rate 12 rad/s)."""
    return cfg.loop_speed / loop_radius(cfg) <= max_rate


def loop_top_z(cfg):
    """Highest centre height of a looped gate: the reference loop (2 r high, from the gate's centre) stays loop_margin under the
    ceiling."""
    return cfg.bounds_hi[2] - cfg.loop_margin - 2 * loop_radius(cfg)


def add_loop(st, cfg, gen):
    """Power loops on a loop_share of the courses (that have a spare gate column): an inner gate k (not the first, not the finish)
    is listed twice in a row, so the course goes ... gate k, gate k again, gate k+1 ... The new loop leg (k+1) has no obstacles;
    later gates and their legs' obstacles move one column on. The looped gate is upright and stands no higher than loop_top_z;
    obstacles whose footprint comes within 1 m of the loop's plan-view footprint (from r + 1 m before to r + 1 m beyond the gate
    along its pass direction, 1.5 m either side, r the room the ceiling leaves for a circular loop) are switched off."""
    assert loop_rate_ok(cfg), "the reference power loop needs more than the rate limit"
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    rand = lambda *s: torch.rand(N, *s, generator=gen, device=dev)
    u = rand(2)
    n = st.n_gates
    has = (u[:, 0] < cfg.loop_share) & (n < G) & (n >= 3) & (loop_top_z(cfg) >= 1.2)
    k = 1 + (u[:, 1] * (n - 2).clamp(min=1)).long().clamp(max=G - 3)          # looped gate: 1 .. n - 2
    col = torch.arange(G, device=dev)[None]
    src = torch.where(has[:, None] & (col > k[:, None]), col - 1, col)          # gate column j takes old column src
    dead_leg = has[:, None] & (col == k[:, None] + 1)                           # the loop leg: no obstacles

    def per_slot(per):                                                          # slot mapping for per-leg obstacle slots
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, dead_leg.gather(1, leg)

    cs, cdead = per_slot(C)
    bs, bdead = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n + has.long()
    last = col == out["n_gates"][:, None] - 1
    out["gate_last"] = last.float()
    # looped gate: upright, low enough for the loop under the ceiling (both visits are the same gate)
    lp = has[:, None] & ((col == k[:, None]) | (col == k[:, None] + 1))
    z = out["gate_pos"][..., 2]
    z = torch.where(lp, z.clamp(max=loop_top_z(cfg)), z)
    out["gate_pos"] = torch.cat((out["gate_pos"][..., :2], z[..., None]), -1)
    out["gate_pitch"] = torch.where(lp, 0.0, out["gate_pitch"])
    out["gate_roll"] = torch.where(lp, 0.0, out["gate_roll"])
    # clear the loop's footprint
    gk = out["gate_pos"].gather(1, k[:, None, None].expand(-1, 1, 3))[:, 0]
    yk = out["gate_yaw"].gather(1, k[:, None])[:, 0]
    r = ((cfg.bounds_hi[2] - cfg.loop_margin - gk[:, 2]) / 2).clamp(min=loop_radius(cfg))
    nx, ny = yk.cos(), yk.sin()

    def clear(xy, R):
        rel = xy - gk[:, None, :2]
        ax = rel[..., 0] * nx[:, None] + rel[..., 1] * ny[:, None]
        ay = rel[..., 1] * nx[:, None] - rel[..., 0] * ny[:, None]
        ox, oy = torch.relu(ax.abs() - (r[:, None] + 1.0)), torch.relu(ay.abs() - 1.5)
        return (ox * ox + oy * oy >= (R + 1.0) ** 2) | ~has[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    return type(st)(**out)


# ------------------------------------------------------------------ tilted gates
# ------------------------------------------------------------------ three-gate power loop (owner's definition)
def pl3_outer(cfg):
    """Outer frame width 2 (gate_half + gate_border) (1.92 m by default): the centre spacing of two touching frames."""
    return 2 * (cfg.gate_half + cfg.gate_border)


def pl3_speed(h, tw=4.0, g=9.81):
    """Highest speed (m/s) for a circular loop of diameter h (x to x+1, m) at thrust-to-weight tw: at the bottom thrust must give the
    centripetal v^2/r and hold up gravity, v^2/r + g <= tw g, so v <= sqrt((tw - 1) g r), r = h / 2. The pitch rate v / r it needs
    is then sqrt((tw - 1) g / r), within 12 rad/s for r >= (tw - 1) g / 144 (0.2 m at tw 4). Touching frames: h = 1.92 m,
    v <= 5.32 m/s, 5.5 rad/s. At the top the drone is inverted:
    v^2 / r >= g, so v >= sqrt(g r), which is below the limit for any tw >= 2."""
    return ((tw - 1) * g * h / 2) ** 0.5


def pl3_ok(h, tw=4.0, max_rate=12.0, g=9.81):
    """The reference loop of diameter h is flyable: the pitch rate at the highest speed is within max_rate and the top speed
    window sqrt(g r) .. pl3_speed is not empty."""
    r = h / 2
    v = pl3_speed(h, tw, g)
    return (v / r <= max_rate) and (g * r <= v * v)


def add_pl3(st, cfg, gen):
    """Three-gate power loops on a pl3_share of the courses with two spare gate columns: an inner gate x (not the first, not the
    finish, at least pl3_lead from the gate before it) is followed by two new gates (pl3_ok: a loop of that height is flyable).
    Gate x+1 stands pl3_vert above x and
    pl3_mid * s to the side, facing the other way; gate x+2 stands s to the side at x's height, facing like x (s from pl3_lat,
    the side left or right at random). Later gates and their legs' obstacles move two columns on; the two new legs have no
    obstacles; obstacles within 1.5 m of the element's plan footprint are switched off; a course whose other gates come within 3 m of the
    element (plan view) keeps no element. Gate x drops if needed so that x+1's frame top stays 0.1 m under the ceiling. All three
    gates are upright (tilt skips them)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    u = torch.rand(N, 8, generator=gen, device=dev)
    n = st.n_gates
    k = 1 + (u[:, 1] * (n - 2).clamp(min=1)).long().clamp(max=G - 4)                # gate x: 1 .. n - 2
    outer = pl3_outer(cfg)                                                           # spacings below it would overlap the frames
    h = torch.where(u[:, 2] < cfg.pl3_touch, outer, cfg.pl3_vert[0] + (cfg.pl3_vert[1] - cfg.pl3_vert[0]) * u[:, 3]).clamp(min=outer)
    a = torch.where(u[:, 4] < cfg.pl3_touch, outer, cfg.pl3_lat[0] + (cfg.pl3_lat[1] - cfg.pl3_lat[0]) * u[:, 5]).clamp(min=outer)
    side = torch.where(u[:, 6] < 0.5, 1.0, -1.0)                                     # +1 left, -1 right
    gx = st.gate_pos.gather(1, k[:, None, None].expand(-1, 1, 3))[:, 0]
    gp = st.gate_pos.gather(1, (k - 1)[:, None, None].expand(-1, 1, 3))[:, 0]
    yx = st.gate_yaw.gather(1, k[:, None])[:, 0]
    zmax = cfg.bounds_hi[2] - outer / 2 - 0.1 - h                                    # x+1's frame stays under the ceiling
    has = ((u[:, 0] < cfg.pl3_share) & (n + 2 <= G) & (n >= 3) & ((gx - gp)[:, :2].norm(dim=-1) >= cfg.pl3_lead) & (zmax >= 1.0)
           & ~loop_legs(st).any(1)                                     # not on a course with a same-gate loop
           & torch.tensor([pl3_ok(float(v)) for v in h.tolist()], device=dev))
    zx = torch.minimum(gx[:, 2], zmax)
    fwd = torch.stack((yx.cos(), yx.sin()), 1)
    left = torch.stack((-yx.sin(), yx.cos()), 1)
    lat = (side * a)[:, None] * left
    p0 = torch.cat((gx[:, :2], zx[:, None]), 1)
    p1 = torch.cat((gx[:, :2] + cfg.pl3_mid * lat, (zx + h)[:, None]), 1)
    p2 = torch.cat((gx[:, :2] + lat, zx[:, None]), 1)
    # other gates must stand clear of the element (plan view, 3 m from the footprint's segment x .. x+2)
    col = torch.arange(G, device=dev)[None]
    other = (col != k[:, None]) & (col < n[:, None])
    q = st.gate_pos[..., :2]
    seg = p2[:, None, :2] - p0[:, None, :2]
    t = (((q - p0[:, None, :2]) * seg).sum(-1) / seg.square().sum(-1).clamp(min=1e-6)).clamp(0, 1)
    dist = (q - p0[:, None, :2] - t[..., None] * seg).norm(dim=-1)
    has = has & ~((dist < 3.0) & other).any(1)
    src = torch.where(has[:, None] & (col > k[:, None]), (col - 2).clamp(min=0), col)       # gate column j takes old column src
    new_leg = has[:, None] & ((col == k[:, None] + 1) | (col == k[:, None] + 2))

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg)

    cs, cdead = per_slot(C)
    bs, bdead = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n + 2 * has.long()
    out["gate_last"] = (col == out["n_gates"][:, None] - 1).float()
    hm = has[:, None, None]
    pos = out["gate_pos"]
    for j, pj in ((0, p0), (1, p1), (2, p2)):
        pos = torch.where(hm & (col == k[:, None] + j)[..., None], pj[:, None], pos)
    out["gate_pos"] = pos
    out["gate_yaw"] = torch.where(has[:, None] & (col == k[:, None] + 1), yx[:, None] + math.pi, out["gate_yaw"])
    el = has[:, None] & (col >= k[:, None]) & (col <= k[:, None] + 2)
    out["gate_yaw"] = torch.where(el & (col != k[:, None] + 1), yx[:, None], out["gate_yaw"])
    out["gate_pitch"] = torch.where(el, 0.0, out["gate_pitch"])
    out["gate_roll"] = torch.where(el, 0.0, out["gate_roll"])
    # obstacles: nothing within 1.5 m of the footprint (along the heading: loop radius h/2 + 1 either side of the gates' plane;
    # sideways: from 1.5 m beyond x to 1.5 m beyond x+2)
    r = h / 2 + 1.0

    def clear(xy, R):
        rel = xy - p0[:, None, :2]
        ax = (rel * fwd[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1) * side[:, None]                           # towards x+2
        ox = torch.relu(ax.abs() - r[:, None])
        oy = torch.relu(torch.maximum(-ay - 1.0, ay - a[:, None] - 1.0))
        return (ox * ox + oy * oy >= (R + 1.5) ** 2) | ~has[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    return type(st)(**out)


# ------------------------------------------------------------------ split-S
def split_ok(h, tw=4.0, max_rate=12.0, g=9.81):
    """The split-S's descending half-loop from U down to L (diameter h, the centre spacing) is flyable: the same circle as the
    three-gate loop's (pl3_ok: speed <= sqrt((tw - 1) g h / 2) for the thrust at the bottom, pitch rate v / r <= max_rate)."""
    return pl3_ok(h, tw, max_rate, g)


def split_heights(z, h, cfg):
    """(z_L, z_U, ok) for a split-S of spacing h replacing a gate at centre height z: the element keeps its middle at z where it
    can; L's centre stays at or above split_floor, U's frame top 0.1 m under the ceiling. ok: both fit (h <= the room)."""
    outer = pl3_outer(cfg)
    top = cfg.bounds_hi[2] - 0.1 - outer / 2 - h                  # highest L centre
    zl = torch.minimum((z - h / 2).clamp(min=cfg.split_floor), torch.as_tensor(top))
    return zl, zl + h, torch.as_tensor(top) >= cfg.split_floor


def _split_build(st, cfg, k, h, lat, sig, phi, on):
    """The state with a split-S at gate k (U) for the courses `on` (others unchanged), and whether each placement is legal."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    n = st.n_gates
    col = torch.arange(G, device=dev)[None]
    g = lambda x, i: x.gather(1, i.clamp(0, G - 1).view(N, 1, *[1] * (x.dim() - 2)).expand(N, 1, *x.shape[2:]))[:, 0]
    pk, yk = g(st.gate_pos, k), g(st.gate_yaw, k)
    d = torch.stack((yk.cos(), yk.sin()), 1)
    left = torch.stack((-yk.sin(), yk.cos()), 1)
    zl, zu, hok = split_heights(pk[:, 2], h, cfg)
    last = k == n - 1                                             # U was the finish: L is the finish now, nothing turns
    nxt = g(st.gate_pos, k + 1)
    hout = torch.atan2(nxt[:, 1] - pk[:, 1], nxt[:, 0] - pk[:, 0])
    theta = torch.where(last, 0.0, yk + math.pi + sig * phi - hout)
    lyaw = yk + math.pi + torch.where(last, 0.0, sig * torch.clamp(phi / 2, max=math.radians(25.0)))
    src = torch.where(on[:, None] & (col > k[:, None]), (col - 1).clamp(min=0), col)
    new_leg = on[:, None] & (col == k[:, None] + 1)
    n2 = n + on.long()
    rot_g = on[:, None] & (col > k[:, None] + 1) & (col < n2[:, None])
    c, s = theta.cos()[:, None], theta.sin()[:, None]
    piv = pk[:, None, :2]

    def turn(xy, m):
        r = xy - piv
        return torch.where(m[..., None], piv + torch.stack((r[..., 0] * c - r[..., 1] * s, r[..., 0] * s + r[..., 1] * c), -1), xy)

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg), rot_g.gather(1, leg)

    cs, cdead, crot = per_slot(C)
    bs, bdead, brot = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n2
    out["gate_last"] = (col == n2[:, None] - 1).float()
    pos = out["gate_pos"]
    pos = torch.cat((turn(pos[..., :2], rot_g), pos[..., 2:]), -1)
    pU = torch.cat((pk[:, :2], zu[:, None]), 1)
    pL = torch.cat((pk[:, :2] + lat[:, None] * left, zl[:, None]), 1)
    pos = torch.where((on[:, None] & (col == k[:, None]))[..., None], pU[:, None], pos)
    pos = torch.where(new_leg[..., None], pL[:, None], pos)
    out["gate_pos"] = pos
    yaw = torch.where(rot_g, out["gate_yaw"] + theta[:, None], out["gate_yaw"])
    yaw = torch.where(on[:, None] & (col == k[:, None]), yk[:, None], yaw)
    out["gate_yaw"] = torch.where(new_leg, lyaw[:, None], yaw)
    el = on[:, None] & ((col == k[:, None]) | new_leg)
    out["gate_pitch"] = torch.where(el, 0.0, out["gate_pitch"])
    out["gate_roll"] = torch.where(el, 0.0, out["gate_roll"])
    out["cyl_xy"] = turn(out["cyl_xy"], crot)
    out["box_pos"] = torch.cat((turn(out["box_pos"][..., :2], brot), out["box_pos"][..., 2:]), -1)
    out["box_yaw"] = torch.where(brot, out["box_yaw"] + theta[:, None], out["box_yaw"])
    # obstacles: none within 1.5 m of the element (plan): from 1.5 m behind the gates to 1.5 m beyond the half-loop (radius h / 2)
    a0, a1 = -1.5, h / 2 + 1.5

    def clear(xy, R):
        rel = xy - piv
        ax = (rel * d[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1)
        ox = torch.relu(torch.maximum(a0 - ax, ax - a1[:, None]))
        oy = torch.relu(ay.abs() - lat.abs()[:, None] - 1.0)
        return (ox * ox + oy * oy >= (R + 1.5) ** 2) | ~on[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    new = _sync_centres(type(st)(**out))

    # legality of each placement
    P = new.gate_pos
    prev = g(P, k - 1)
    lead = (pk[:, :2] - prev[:, :2]).norm(dim=-1)
    ok = hok & (lead >= cfg.split_lead) & ((zu - prev[:, 2]).abs() <= 0.7 * lead)
    after = g(P, k + 2)
    dex = (after[:, :2] - pL[:, :2]).norm(dim=-1)
    ok = ok & (last | ((after[:, 2] - zl).abs() <= 0.7 * dex))
    real = col < n2[:, None]
    lo, hi = torch.tensor(cfg.bounds_lo[:2], device=dev) + 3, torch.tensor(cfg.bounds_hi[:2], device=dev) - 3
    inb = ((P[..., :2] >= lo) & (P[..., :2] <= hi)).all(-1) | ~real
    ok = ok & inb.all(1)
    # the course before U and the turned course after L keep split_clear apart (3D, sampled legs), except within 2.5 m (plan) of
    # the element where the approach and the exit meet; nothing but U and L within h / 2 + 1.5 of the half-loop's far point
    S = 10
    a = torch.cat((new.start_pos[:, None], P[:, :-1]), 1)                       # leg j: a_j -> P_j
    t = torch.linspace(0, 1, S, device=dev)[None, None, :, None]
    pts = a[:, :, None] + (P - a)[:, :, None] * t                               # (N,G,S,3)
    j = col[..., None].expand(N, G, S)
    early = (j <= k[:, None, None])
    late = (j >= k[:, None, None] + 2) & (j < n2[:, None, None])
    far = (pts[..., :2] - piv[:, :, None]).norm(dim=-1) > 2.5
    pts, early, late = pts.flatten(1, 2), (early & far).flatten(1), (late & far).flatten(1)
    if use_fused(dev):
        ok = ok & (masked_self_min(pts, early, late) >= cfg.split_clear)
    else:
        dist = torch.cdist(pts, pts)
        big = torch.where(early[:, :, None] & late[:, None, :], dist, torch.full_like(dist, 1e9))
        ok = ok & (big.amin((1, 2)) >= cfg.split_clear)
    cen = torch.cat((pk[:, :2] + (h / 2)[:, None] * d, ((zu + zl) / 2)[:, None]), 1)
    dl = (pts - cen[:, None]).norm(dim=-1)
    ok = ok & (torch.where(early | late, dl, 1e9).amin(1) >= h / 2 + 1.5)
    other = real & (col != k[:, None]) & ~new_leg
    dg = (P[..., :2] - cen[:, None, :2]).norm(dim=-1)
    ok = ok & (torch.where(other, dg, 1e9).amin(1) >= h / 2 + 3.0)
    return new, ok


def add_split(st, cfg, gen):
    """Split-S on a split_share of the courses with a spare gate column and no three-gate or same-gate loop (and no moving
    obstacles): an inner gate k (not the first, nor the finish unless the course has only 2 gates) becomes U, at its place and heading; a new gate L goes split_vert below it
    (split_heights), up to split_lat to the side, facing back; the course after L turns about U so that its first leg leaves
    split_exit_deg left or right of straight back, with its obstacles. Up to split_tries placements (gate, spacing, offset, side)
    are tried; a course where none is legal (_split_build: lead and slopes, arena, split_clear, the half-loop's room) keeps none.
    Obstacles within 1.5 m of the element are switched off; U and L stay upright (tilt skips them)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    T = cfg.split_tries
    u = torch.rand(N, 1 + 6 * T, generator=gen, device=dev)
    el3 = pl3_legs(st)
    has3 = el3.any(1)
    combo = getattr(cfg, "split_pl3", False)    # a split-S may also go on a course with a three-gate loop (away from it)
    want = (u[:, 0] < cfg.split_share) & (n + 1 <= G) & (n >= 2) & (~has3 if not combo else torch.ones_like(has3)) & ~loop_legs(st).any(1)
    x3 = (el3.float().argmax(1) - 1).clamp(min=0)   # column of the loop's gate x (where there is one)
    G_ = el3.shape[1]
    x3e = (G_ - 1 - torch.flip(el3.long(), [1]).argmax(1)).clamp(min=0)   # its last gate (x + 2; x + 2 L for a multi-loop)
    if hasattr(st, "cyl_mv"):
        want = want & (st.cyl_mv[..., :2].abs().flatten(1).amax(1) == 0) & (st.box_mv[..., :2].abs().flatten(1).amax(1) == 0)
    outer = pl3_outer(cfg)
    has = torch.zeros_like(want)
    cur = st
    for i in range(T):
        v = u[:, 1 + 6 * i: 7 + 6 * i]
        k = (1 + (v[:, 0] * (n - 2).clamp(min=1)).long()).clamp(max=G - 2).minimum((n - 2).clamp(min=1))   # not the finish (n > 2)
        h = torch.where(v[:, 1] < cfg.split_touch, outer, cfg.split_vert[0] + (cfg.split_vert[1] - cfg.split_vert[0]) * v[:, 2]).clamp(min=outer)
        hok = torch.tensor([split_ok(float(x)) for x in h.tolist()], device=dev)
        lat = cfg.split_lat * (2 * v[:, 3] - 1)
        sig = torch.where(v[:, 4] < 0.5, 1.0, -1.0)
        phi = torch.deg2rad(cfg.split_exit_deg[0] + (cfg.split_exit_deg[1] - cfg.split_exit_deg[0]) * v[:, 5])
        on = want & ~has & hok
        if combo:       # U is none of the loop's gates nor the gate before x (x keeps its lead); the loop moves rigidly with the course
            on = on & ~(has3 & (k >= x3 - 1) & (k <= x3e))
        if not bool(on.any()):
            if combo:
                continue
            break
        new, ok = _split_build(st, cfg, k, h, lat, sig, phi, on)
        take = on & ok
        m = lambda x: take.view(-1, *[1] * (x.dim() - 1))
        cur = type(st)(**{name: torch.where(m(x), getattr(new, name), x) for name, x in vars(cur).items()})
        has = has | take
    return cur


# ------------------------------------------------------------------ helpers for the elements that move obstacles
def _sync_centres(st):
    """Moving-capable states (MovingTrackState): the motion centre of every standing-still slot follows its position, so that a
    builder that moved or turned obstacles (cyl_xy, box_pos) keeps them there when Track.advance recomputes positions from the
    centres. Slots that move are left alone (the builders skip courses with moving obstacles). No-op for static states."""
    if not hasattr(st, "cyl_c") or st.cyl_c is None:
        return st
    still_c = (st.cyl_mv[..., :2].abs().sum(-1) == 0)[..., None]
    still_b = (st.box_mv[..., :2].abs().sum(-1) == 0)[..., None]
    st.cyl_c = torch.where(still_c, st.cyl_xy, st.cyl_c)
    st.box_c = torch.where(still_b, st.box_pos[..., :2], st.box_c)
    return st


def _moving(st):
    """(N,) the course has an obstacle that moves."""
    if not hasattr(st, "cyl_mv") or st.cyl_mv is None:
        return torch.zeros(st.gate_yaw.shape[0], dtype=torch.bool, device=st.gate_yaw.device)
    return (st.cyl_mv[..., :2].abs().flatten(1).amax(1) > 0) | (st.box_mv[..., :2].abs().flatten(1).amax(1) > 0)


def _leg_points(st, S=10):
    """(N,G,S,3) points along every leg (start or gate j-1 -> gate j)."""
    P = st.gate_pos
    a = torch.cat((st.start_pos[:, None], P[:, :-1]), 1)
    t = torch.linspace(0, 1, S, device=P.device)[None, None, :, None]
    return a[:, :, None] + (P - a)[:, :, None] * t


def _apart(pts, A, B, near, dmin):
    """(N,) the leg points of legs A (N,G) and legs B (N,G) keep dmin apart (3D), ignoring points within near[i] (plan, list of
    ((N,2) centre, (N,) radius)) of any given centre."""
    N, G, S, _ = pts.shape
    keep = torch.ones(N, G, S, dtype=torch.bool, device=pts.device)
    for c, r in near:
        keep = keep & ((pts[..., :2] - c[:, None, None]).norm(dim=-1) > r[:, None, None])
    a = (A[..., None] & keep).flatten(1)
    b = (B[..., None] & keep).flatten(1)
    q = pts.flatten(1, 2)
    if use_fused(q.device):
        return masked_self_min(q, a, b) >= dmin
    dist = torch.cdist(q, q)
    big = torch.where(a[:, :, None] & b[:, None, :], dist, torch.full_like(dist, 1e9))
    return big.amin((1, 2)) >= dmin


# ------------------------------------------------------------------ multi-loop power loop (24 Dec 2026)
def add_mloop(st, cfg, gen):
    """Multi-loop power loops on an mloop_share of the courses with 2 L spare gate columns and no three-gate or same-gate loop, no
    moving obstacles: the three-gate loop chained L times (L from mloop_loops). An inner gate x (not the first, not the finish, at
    least pl3_lead from the gate before) is followed by 2 L new gates: for loop i = 1 .. L, a top gate h above x and ((i - 1) +
    pl3_mid) s to the side, facing the other way (flown backwards), then a bottom gate i s to the side at x's height, facing like x
    (h from mloop_vert, s from mloop_lat, pl3_touch: either exactly touching; side left or right at random). Each loop is pl3_ok.
    Later gates and their legs' obstacles move 2 L columns on (keeping their places); the new legs have no obstacles; obstacles
    within 1.5 m of the element's plan footprint are switched off. A course keeps no element if: x+1's frame would not fit under the
    ceiling (x drops as for pl3), an element gate is within 3 m of the arena wall, another gate is within 3 m of the footprint, the
    leg from the last bottom gate to the next gate is shorter than pl3_lead or meets that gate's heading at more than mloop_exit_deg,
    or that leg (or the footprint) comes within 3 m of another leg away from the element. All gates of the element stay upright."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    u = torch.rand(N, 9, generator=gen, device=dev)
    n = st.n_gates
    lo_L, hi_L = int(min(cfg.mloop_loops)), int(max(cfg.mloop_loops))
    L = lo_L + (u[:, 7] * (hi_L - lo_L + 1)).long().clamp(max=hi_L - lo_L)            # loops (N,)
    k = (1 + (u[:, 1] * (n - 2).clamp(min=1)).long()).clamp(max=G - 2)               # gate x: 1 .. n - 2
    outer = pl3_outer(cfg)
    v0, v1 = cfg.mloop_vert
    l0, l1 = cfg.mloop_lat
    h = torch.where(u[:, 2] < cfg.pl3_touch, outer, v0 + (v1 - v0) * u[:, 3]).clamp(min=outer)
    a = torch.where(u[:, 4] < cfg.pl3_touch, outer, l0 + (l1 - l0) * u[:, 5]).clamp(min=outer)
    side = torch.where(u[:, 6] < 0.5, 1.0, -1.0)
    g1 = lambda x, i: x.gather(1, i.clamp(0, G - 1).view(N, 1, *[1] * (x.dim() - 2)).expand(N, 1, *x.shape[2:]))[:, 0]
    gx, gp, yx = g1(st.gate_pos, k), g1(st.gate_pos, k - 1), g1(st.gate_yaw, k)
    gnext = g1(st.gate_pos, k + 1)                                                   # the gate after x (moves 2 L columns on)
    ynext = g1(st.gate_yaw, k + 1)
    zmax = cfg.bounds_hi[2] - outer / 2 - 0.1 - h
    has = ((u[:, 0] < cfg.mloop_share) & (n + 2 * L <= G) & (n >= 3) & ((gx - gp)[:, :2].norm(dim=-1) >= cfg.pl3_lead) & (zmax >= 1.0)
           & ~loop_legs(st).any(1) & ~pl3_legs(st).any(1) & ~_moving(st)
           & torch.tensor([pl3_ok(float(v)) for v in h.tolist()], device=dev))
    zx = torch.minimum(gx[:, 2], zmax)
    fwd = torch.stack((yx.cos(), yx.sin()), 1)
    left = torch.stack((-yx.sin(), yx.cos()), 1)
    lat = (side * a)[:, None] * left                                                 # (N,2) one loop's drift
    p0 = torch.cat((gx[:, :2], zx[:, None]), 1)
    pend = torch.cat((gx[:, :2] + L[:, None] * lat, zx[:, None]), 1)                 # the last bottom gate
    col = torch.arange(G, device=dev)[None]
    # gate j of the element (j = 0 .. 2 L): offsets along lat and up
    j = (col - k[:, None]).clamp(min=0)                                              # (N,G)
    top = (j % 2) == 1
    i_loop = (j + 1) // 2                                                            # loop number of gate j (j >= 1)
    off = torch.where(top, (i_loop - 1).float() + cfg.pl3_mid, i_loop.float())        # in drift units
    el = has[:, None] & (col >= k[:, None]) & (col <= (k + 2 * L)[:, None])
    epos = torch.cat((p0[:, None, :2] + off[..., None] * lat[:, None], (zx[:, None] + torch.where(top, h[:, None], 0.0))[..., None]), -1)
    # arena: every element gate 3 m inside the walls
    lo_b, hi_b = torch.tensor(cfg.bounds_lo[:2], device=dev) + 3, torch.tensor(cfg.bounds_hi[:2], device=dev) - 3
    inb = ((epos[..., :2] >= lo_b) & (epos[..., :2] <= hi_b)).all(-1) | ~el
    has = has & inb.all(1)
    # other gates clear of the footprint (plan, 3 m from the segment x .. last)
    other = (col != k[:, None]) & (col < n[:, None])
    q = st.gate_pos[..., :2]
    seg = pend[:, None, :2] - p0[:, None, :2]
    t = (((q - p0[:, None, :2]) * seg).sum(-1) / seg.square().sum(-1).clamp(min=1e-6)).clamp(0, 1)
    dist = (q - p0[:, None, :2] - t[..., None] * seg).norm(dim=-1)
    has = has & ~((dist < 3.0) & other).any(1)
    # the exit leg: long enough, and meets the next gate's heading within mloop_exit_deg
    ex = gnext[:, :2] - pend[:, :2]
    exl = ex.norm(dim=-1).clamp(min=1e-6)
    cos_in = (ex[:, 0] * ynext.cos() + ex[:, 1] * ynext.sin()) / exl
    has = has & (exl >= cfg.pl3_lead) & (cos_in >= math.cos(math.radians(cfg.mloop_exit_deg)))
    el = has[:, None] & (col >= k[:, None]) & (col <= (k + 2 * L)[:, None])         # the element's gates (final has)
    src = torch.where(has[:, None] & (col > k[:, None]), (col - 2 * L[:, None]).clamp(min=0), col)   # gate column takes old column src
    new_leg = has[:, None] & (col > k[:, None]) & (col <= (k + 2 * L)[:, None])

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg)

    cs, cdead = per_slot(C)
    bs, bdead = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n + 2 * L * has.long()
    out["gate_last"] = (col == out["n_gates"][:, None] - 1).float()
    out["gate_pos"] = torch.where(el[..., None], epos, out["gate_pos"])
    out["gate_yaw"] = torch.where(el, torch.where(top, yx[:, None] + math.pi, yx[:, None]), out["gate_yaw"])
    out["gate_pitch"] = torch.where(el, 0.0, out["gate_pitch"])
    out["gate_roll"] = torch.where(el, 0.0, out["gate_roll"])
    r = h / 2 + 1.0
    span = L.float() * a

    def clear(xy, R):
        rel = xy - p0[:, None, :2]
        ax = (rel * fwd[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1) * side[:, None]                           # towards the drift
        ox = torch.relu(ax.abs() - r[:, None])
        oy = torch.relu(torch.maximum(-ay - 1.0, ay - span[:, None] - 1.0))
        return (ox * ox + oy * oy >= (R + 1.5) ** 2) | ~has[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    new = type(st)(**out)
    # the exit leg and the footprint keep 3 m from the other legs (away from the element's ends)
    pts = _leg_points(new)
    n2 = new.n_gates
    ex_leg = col == (k + 2 * L + 1)[:, None]                                         # last bottom gate -> next gate
    fp = el & (col > k[:, None])                                                     # the element's own legs
    far = (col < k[:, None]) | ((col > (k + 2 * L + 1)[:, None]) & (col < n2[:, None]))   # legs before the one into x, after the exit leg
    into = col == k[:, None]
    rad = torch.full_like(h, 3.0)
    ok = _apart(pts, ex_leg, far | into, [(pend[:, :2], rad), (p0[:, :2], rad), (g1(new.gate_pos, k + 2 * L + 1)[:, :2], rad)], 3.0)
    ok = ok & _apart(pts, fp, far, [(p0[:, :2], rad)], 3.0)
    keep = ~has | ok
    m = lambda x: (has & ~keep).view(-1, *[1] * (x.dim() - 1))
    return type(st)(**{name: torch.where(m(x), getattr(st, name), x) for name, x in vars(new).items()})


# ------------------------------------------------------------------ 180-degree hairpin (24 Dec 2026)
def _hp_build(st, cfg, k, lat, along, dz, phi, on):
    """The state with a hairpin at gate k (A) for the courses `on`, and whether each placement is legal. B stands at
    A + along d + lat left (d = A's heading), height A + dz (kept 1.0 m up and under the ceiling), facing back (yaw + pi, turned up to
    20 deg toward the exit); the course after B is A's old continuation moved rigidly so that A goes to B and turned by theta about
    it, so its first leg leaves B at yaw + pi + sig phi, sig = -sign(lat): away from the approach side."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    n = st.n_gates
    col = torch.arange(G, device=dev)[None]
    g = lambda x, i: x.gather(1, i.clamp(0, G - 1).view(N, 1, *[1] * (x.dim() - 2)).expand(N, 1, *x.shape[2:]))[:, 0]
    pk, yk = g(st.gate_pos, k), g(st.gate_yaw, k)
    d = torch.stack((yk.cos(), yk.sin()), 1)
    left = torch.stack((-yk.sin(), yk.cos()), 1)
    outer = pl3_outer(cfg)
    zB = (pk[:, 2] + dz).clamp(min=1.0, max=cfg.bounds_hi[2] - 0.1 - outer / 2)
    pB = torch.cat((pk[:, :2] + along[:, None] * d + lat[:, None] * left, zB[:, None]), 1)
    sig = -torch.sign(lat)
    nxt = g(st.gate_pos, k + 1)
    hout = torch.atan2(nxt[:, 1] - pk[:, 1], nxt[:, 0] - pk[:, 0])
    theta = yk + math.pi + sig * phi - hout
    byaw = yk + math.pi + sig * torch.clamp(phi / 2, max=math.radians(20.0))
    src = torch.where(on[:, None] & (col > k[:, None]), (col - 1).clamp(min=0), col)
    new_leg = on[:, None] & (col == k[:, None] + 1)
    n2 = n + on.long()
    moved = on[:, None] & (col > k[:, None] + 1) & (col < n2[:, None])
    c, s = theta.cos()[:, None], theta.sin()[:, None]
    piv, dst = pk[:, None, :2], pB[:, None, :2]

    def move(xy, m):
        r = xy - piv
        return torch.where(m[..., None], dst + torch.stack((r[..., 0] * c - r[..., 1] * s, r[..., 0] * s + r[..., 1] * c), -1), xy)

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg), moved.gather(1, leg)

    cs, cdead, cmov = per_slot(C)
    bs, bdead, bmov = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n2
    out["gate_last"] = (col == n2[:, None] - 1).float()
    pos = out["gate_pos"]
    pos = torch.cat((move(pos[..., :2], moved), pos[..., 2:]), -1)
    pos = torch.where(new_leg[..., None], pB[:, None], pos)
    out["gate_pos"] = pos
    yaw = torch.where(moved, out["gate_yaw"] + theta[:, None], out["gate_yaw"])
    out["gate_yaw"] = torch.where(new_leg, byaw[:, None], yaw)
    el = on[:, None] & ((col == k[:, None]) | new_leg)
    out["gate_pitch"] = torch.where(el, 0.0, out["gate_pitch"])
    out["gate_roll"] = torch.where(el, 0.0, out["gate_roll"])
    out["cyl_xy"] = move(out["cyl_xy"], cmov)
    out["box_pos"] = torch.cat((move(out["box_pos"][..., :2], bmov), out["box_pos"][..., 2:]), -1)
    out["box_yaw"] = torch.where(bmov, out["box_yaw"] + theta[:, None], out["box_yaw"])
    # obstacles: none within 1.5 m of the element (plan): from 1.5 m behind A and B to 1.5 m beyond the turn (radius |lat| / 2
    # beyond the further gate), sideways from 1 m outside A to 1 m outside B
    a0 = torch.minimum(torch.zeros_like(along), along) - 1.5
    a1 = torch.maximum(torch.zeros_like(along), along) + lat.abs() / 2 + 1.5
    sgn = torch.sign(lat)

    def clear(xy, R):
        rel = xy - piv
        ax = (rel * d[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1) * sgn[:, None]
        ox = torch.relu(torch.maximum(a0[:, None] - ax, ax - a1[:, None]))
        oy = torch.relu(torch.maximum(-ay - 1.0, ay - lat.abs()[:, None] - 1.0))
        return (ox * ox + oy * oy >= (R + 1.5) ** 2) | ~on[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    new = _sync_centres(type(st)(**out))

    # legality
    P = new.gate_pos
    prev = g(P, k - 1)
    lead = (pk[:, :2] - prev[:, :2]).norm(dim=-1)
    ok = (lead >= cfg.hp_lead) & ((pk[:, 2] - prev[:, 2]).abs() <= 0.7 * lead)
    after = g(P, k + 2)
    dex = (after[:, :2] - pB[:, :2]).norm(dim=-1)
    ok = ok & ((after[:, 2] - zB).abs() <= 0.7 * dex)
    real = col < n2[:, None]
    lo, hi = torch.tensor(cfg.bounds_lo[:2], device=dev) + 3, torch.tensor(cfg.bounds_hi[:2], device=dev) - 3
    inb = ((P[..., :2] >= lo) & (P[..., :2] <= hi)).all(-1) | ~real
    ok = ok & inb.all(1)
    # the course up to A and the moved course after B keep hp_clear apart, away from the element (within |lat| + 2.5 m of A, plan);
    # nothing but A and B within 3 m (plan) of the turn's far point
    pts = _leg_points(new)
    early = col <= k[:, None]
    late = (col >= k[:, None] + 2) & real
    mid = (pk[:, :2] + pB[:, :2]) / 2
    ok = ok & _apart(pts, early, late, [(pk[:, :2], lat.abs() + 2.5), (pB[:, :2], torch.full_like(lat, 2.5))], cfg.hp_clear)
    cen = mid + (torch.maximum(torch.zeros_like(along), along) + lat.abs() / 2)[:, None] * d
    other = real & (col != k[:, None]) & ~new_leg
    dg = (P[..., :2] - cen[:, None]).norm(dim=-1)
    ok = ok & (torch.where(other, dg, 1e9).amin(1) >= lat.abs() / 2 + 3.0)
    return new, ok


def add_hairpin(st, cfg, gen):
    """180-degree hairpins on an hp_share of the courses with a spare gate column, without moving obstacles or a dive (TrackCfg hp_*
    block): an inner gate A (not the first, not the finish; neither A nor the gate after it belongs to a loop, split-S or other
    element) gets a new gate B beside it facing back (_hp_build). Up to hp_tries placements (gate, offset, side, along, height, exit
    angle); a course where none is legal keeps none. Obstacles within 1.5 m of the element are switched off; A and B stay upright."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    T = cfg.hp_tries
    u = torch.rand(N, 1 + 6 * T, generator=gen, device=dev)
    elg = pl3_legs(st) | dive_gates(st) | loop_legs(st)           # element legs (and the dive's gates)
    busy = elg | torch.cat((elg[:, 1:], torch.zeros_like(elg[:, :1])), 1)   # gates at either end of an element leg
    want = (u[:, 0] < cfg.hp_share) & (n + 1 <= G) & (n >= 3) & ~_moving(st) & ~dive_gates(st).any(1)
    has = torch.zeros_like(want)
    cur = st
    for i in range(T):
        v = u[:, 1 + 6 * i: 7 + 6 * i]
        k = (1 + (v[:, 0] * (n - 2).clamp(min=1)).long()).clamp(max=G - 2).minimum((n - 2).clamp(min=1))   # 1 .. n - 2
        free = ~(busy.gather(1, k[:, None])[:, 0] | busy.gather(1, (k + 1).clamp(max=G - 1)[:, None])[:, 0])
        lat = (cfg.hp_lat[0] + (cfg.hp_lat[1] - cfg.hp_lat[0]) * v[:, 1]) * torch.where(v[:, 2] < 0.5, 1.0, -1.0)
        along = cfg.hp_along[0] + (cfg.hp_along[1] - cfg.hp_along[0]) * v[:, 3]
        dz = cfg.hp_dz * (2 * v[:, 4] - 1)
        phi = torch.deg2rad(cfg.hp_exit_deg[0] + (cfg.hp_exit_deg[1] - cfg.hp_exit_deg[0]) * v[:, 5])
        on = want & ~has & free
        if not bool(on.any()):
            continue
        new, ok = _hp_build(st, cfg, k, lat, along, dz, phi, on)
        take = on & ok
        m = lambda x: take.view(-1, *[1] * (x.dim() - 1))
        cur = type(st)(**{name: torch.where(m(x), getattr(new, name), x) for name, x in vars(cur).items()})
        has = has | take
    return cur


# ------------------------------------------------------------------ dive
def dive_joint(cfg):
    """Height (m) from an upright gate's centre down to the mid-plane of a flat gate whose edge meets its bottom bar (or from a flat
    gate's mid-plane down to the centre of an upright gate hanging from its edge): the bar's centre line, gate_half + gate_border / 2
    (0.86 m). The flat frame's 0.1 m depth then lies within the upright frame's 0.2 m bar."""
    return cfg.gate_half + cfg.gate_border / 2


def dive_step(cfg):
    """Plan distance (m) along the heading from an upright gate's centre to the centre of a flat gate touching it: half the upright
    frame's depth plus the flat frame's outer half width (0.05 + 0.96 = 1.01 m). Gate 5's plane is 2 dive_step beyond gate 1's."""
    return cfg.gate_depth / 2 + cfg.gate_half + cfg.gate_border


def dive_speed(r, tw=4.0, g=9.81):
    """Highest speed (m/s) at the end of the pull-out, a quarter circle of radius r (m) from straight down to level under gate 4's far
    edge and gate 5's top bar: at its end, level, thrust must give the centripetal v^2 / r upwards and hold up gravity,
    v^2 / r + g <= tw g, so v <= sqrt((tw - 1) g r). r is at most about dive_joint (0.86 m: through gate 4's and gate 5's centres;
    up to ~1.3 m keeps the drone inside both openings): 5.0 m/s at thrust-to-weight 4, pitch rate v / r = 5.8 rad/s (limit 12).
    The entry (level through gate 1, down through gate 2) is the same turn with gravity helping: free fall alone bends a 3 m/s level
    path down by 0.86 m within 1.26 m."""
    return ((tw - 1) * g * r) ** 0.5


def dive_heights(z, h, cfg):
    """(z1, z5, ok): centre heights of gate 1 and gate 5 for a dive of spacing h replacing a gate at centre height z. The element spans
    2 dive_joint + 2 h from gate 5 up to gate 1 (1.72 m + 2 h); its middle stays at z where it can, gate 5 at or above dive_floor and
    gate 1's frame top 0.1 m under the ceiling. ok: it fits (h <= 2.01 m with the 8 m ceiling and the 1.2 m floor)."""
    span = 2 * dive_joint(cfg) + 2 * h
    top = cfg.bounds_hi[2] - 0.1 - (cfg.gate_half + cfg.gate_border)          # highest gate 1 centre
    z1 = torch.minimum(torch.maximum(z + span / 2, cfg.dive_floor + span), torch.as_tensor(top))
    return z1, z1 - span, cfg.dive_floor + span <= top + 1e-6


def _dive_build(st, cfg, k, h, on):
    """The state with a dive whose gate 1 is gate k, for the courses `on` (others unchanged), and whether each placement is legal."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    n = st.n_gates
    col = torch.arange(G, device=dev)[None]
    g = lambda x, i: x.gather(1, i.clamp(0, G - 1).view(N, 1, *[1] * (x.dim() - 2)).expand(N, 1, *x.shape[2:]))[:, 0]
    pk, yk = g(st.gate_pos, k), g(st.gate_yaw, k)
    f = torch.stack((yk.cos(), yk.sin()), 1)
    left = torch.stack((-yk.sin(), yk.cos()), 1)
    z1, z5, hok = dive_heights(pk[:, 2], h, cfg)
    J, s = dive_joint(cfg), dive_step(cfg)
    last = k == n - 1                                             # gate 1 was the finish: gate 5 is the finish now
    src = torch.where(on[:, None] & (col > k[:, None] + 4), (col - 4).clamp(min=0), col)
    new_leg = on[:, None] & (col > k[:, None]) & (col <= k[:, None] + 4)
    n2 = n + 4 * on.long()
    moved = on[:, None] & (col > k[:, None] + 4) & (col < n2[:, None])
    shift = 2 * s * f                                             # gates after gate 5 and their legs' obstacles move with it

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg), moved.gather(1, leg)

    cs, cdead, cmov = per_slot(C)
    bs, bdead, bmov = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = n2
    out["gate_last"] = (col == n2[:, None] - 1).float()
    pos = out["gate_pos"]
    pos = torch.cat((torch.where(moved[..., None], pos[..., :2] + shift[:, None], pos[..., :2]), pos[..., 2:]), -1)
    zs = (z1, z1 - J, z1 - J - h, z1 - J - 2 * h, z5)
    for j in range(5):
        xy = pk[:, :2] + (0.0 if j == 0 else (s if j < 4 else 2 * s)) * f
        pj = torch.cat((xy, zs[j][:, None]), 1)
        pos = torch.where((on[:, None] & (col == k[:, None] + j))[..., None], pj[:, None], pos)
    out["gate_pos"] = pos
    el = on[:, None] & (col >= k[:, None]) & (col <= k[:, None] + 4)
    flat = el & (col > k[:, None]) & (col < k[:, None] + 4)
    out["gate_yaw"] = torch.where(el, yk[:, None], out["gate_yaw"])
    out["gate_pitch"] = torch.where(flat, -math.pi / 2, torch.where(el, 0.0, out["gate_pitch"]))
    out["gate_roll"] = torch.where(el, 0.0, out["gate_roll"])
    out["cyl_xy"] = torch.where(cmov[..., None], out["cyl_xy"] + shift[:, None], out["cyl_xy"])
    out["box_pos"] = torch.cat((torch.where(bmov[..., None], out["box_pos"][..., :2] + shift[:, None], out["box_pos"][..., :2]),
                                out["box_pos"][..., 2:]), -1)
    # obstacles: none within 1.5 m (plan) of the element's box: from 2 m before gate 1 to 1.5 m beyond gate 5, 1.5 m beyond the
    # frames' outer edges sideways
    a0, a1, w = -2.0, 2 * s + 1.5, cfg.gate_half + cfg.gate_border + 1.5
    piv = pk[:, None, :2]

    def clear(xy, R):
        rel = xy - piv
        ax = (rel * f[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1)
        ox = torch.relu(torch.maximum(a0 - ax, ax - a1))
        oy = torch.relu(ay.abs() - w)
        return (ox * ox + oy * oy >= (R + 1.5) ** 2) | ~on[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    new = _sync_centres(type(st)(**out))

    # legality of each placement
    P = new.gate_pos
    prev = g(P, k - 1)
    lead = (pk[:, :2] - prev[:, :2]).norm(dim=-1)
    ok = hok & (lead >= cfg.dive_lead) & ((z1 - prev[:, 2]).abs() <= 0.7 * lead)
    after = g(P, k + 5)
    dex = (after[:, :2] - P.gather(1, (k + 4).clamp(max=G - 1)[:, None, None].expand(-1, 1, 3))[:, 0, :2]).norm(dim=-1)
    ok = ok & (last | ((after[:, 2] - z5).abs() <= 0.7 * dex))
    real = col < n2[:, None]
    lo, hi = torch.tensor(cfg.bounds_lo[:2], device=dev) + 3, torch.tensor(cfg.bounds_hi[:2], device=dev) - 3
    ok = ok & (((P[..., :2] >= lo) & (P[..., :2] <= hi)).all(-1) | ~real).all(1)
    # every other gate 3 m (plan) from the element's line gate 1 -> gate 5
    e0, e1 = pk[:, None, :2], pk[:, None, :2] + shift[:, None]

    def to_line(q):
        t = (((q - e0) * (e1 - e0)).sum(-1) / (e1 - e0).square().sum(-1).clamp(min=1e-6)).clamp(0, 1)
        return (q - e0 - t[..., None] * (e1 - e0)).norm(dim=-1)

    ok = ok & (torch.where(real & ~el, to_line(P[..., :2]), 1e9).amin(1) >= 3.0)
    # the course before gate 1 and the moved course after gate 5 keep dive_clear apart (3D, sampled legs), away from the element
    S = 10
    a = torch.cat((new.start_pos[:, None], P[:, :-1]), 1)
    t = torch.linspace(0, 1, S, device=dev)[None, None, :, None]
    pts = a[:, :, None] + (P - a)[:, :, None] * t                               # (N,G,S,3)
    j = col[..., None].expand(N, G, S)
    far = to_line(pts[..., :2].flatten(1, 2)).view(N, G, S) > 2.5
    early = (j <= k[:, None, None]) & far
    late = (j >= k[:, None, None] + 5) & (j < n2[:, None, None]) & far
    pts, early, late = pts.flatten(1, 2), early.flatten(1), late.flatten(1)
    if use_fused(pts.device):
        ok = ok & (masked_self_min(pts, early, late) >= cfg.dive_clear)
    else:
        dist = torch.cdist(pts, pts)
        big = torch.where(early[:, :, None] & late[:, None, :], dist, torch.full_like(dist, 1e9))
        ok = ok & (big.amin((1, 2)) >= cfg.dive_clear)
    return new, ok


def add_dive(st, cfg, gen):
    """Dives on a dive_share of the courses with four spare gate columns and no loop, three-gate loop or split-S (and no moving
    obstacles): an inner gate k (not the first; it may be the finish, then gate 5 is) becomes gate 1, at its place and heading,
    raised or lowered by dive_heights; four new gates follow (TrackCfg dive block): three flat ones stacked dive_vert apart
    (dive_touch: the tightest spacing) and an upright exit gate 5, 2 dive_step beyond gate 1 and in line with it. The rest of the
    course moves forward by 2 dive_step with its obstacles. Up to dive_tries placements (gate, spacing) are tried; a course where
    none is legal (_dive_build: lead and slopes, arena, other gates 3 m from the element, dive_clear) keeps none. Obstacles within
    1.5 m of the element are switched off; tilt skips the five gates."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    T = cfg.dive_tries
    u = torch.rand(N, 1 + 3 * T, generator=gen, device=dev)
    want = (u[:, 0] < cfg.dive_share) & (n + 4 <= G) & (n >= 2) & ~pl3_legs(st).any(1) & ~loop_legs(st).any(1)
    if hasattr(st, "cyl_mv"):
        want = want & (st.cyl_mv[..., :2].abs().flatten(1).amax(1) == 0) & (st.box_mv[..., :2].abs().flatten(1).amax(1) == 0)
    has = torch.zeros_like(want)
    cur = st
    for i in range(T):
        v = u[:, 1 + 3 * i: 4 + 3 * i]
        k = (1 + (v[:, 0] * (n - 1).clamp(min=1)).long()).clamp(max=G - 5).minimum((n - 1).clamp(min=1))     # 1 .. n - 1
        lo, hi = cfg.dive_vert
        h = torch.where(v[:, 1] < cfg.dive_touch, torch.full_like(v[:, 2], lo), lo + (hi - lo) * v[:, 2])
        on = want & ~has
        if not bool(on.any()):
            break
        new, ok = _dive_build(st, cfg, k, h, on)
        take = on & ok
        m = lambda x: take.view(-1, *[1] * (x.dim() - 1))
        cur = type(st)(**{name: torch.where(m(x), getattr(new, name), x) for name, x in vars(cur).items()})
        has = has | take
    return cur


def frame_extent(pitch, roll, cfg):
    """Vertical half extent (m) of a gate's outer frame, depth included, for these pitch and roll (any shape)."""
    outer = cfg.gate_half + cfg.gate_border
    cp, sp, cr, sr = pitch.cos(), pitch.sin().abs(), roll.cos().abs(), roll.sin().abs()
    return outer * (cr + sr) * cp + 0.5 * cfg.gate_depth * sp


def add_tilt(st, cfg, gen):
    """Tilt gates of a tilt_share of the courses (module docstring). Returns a new state; untilted gates keep every value."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    rand = lambda *s: torch.rand(N, *s, generator=gen, device=dev)
    u = rand(G, 5)
    course = rand() < cfg.tilt_share
    k = torch.arange(G, device=dev)[None]
    tilted = course[:, None] & (k < st.n_gates[:, None] - 1) & (u[..., 0] < cfg.tilt_gates)
    if cfg.pl3_share > 0 or cfg.split_share > 0 or getattr(cfg, "mloop_share", 0) > 0 or getattr(cfg, "hp_share", 0) > 0:
        # the gates of a three-gate loop, multi-loop, split-S or hairpin stay upright
        el = pl3_legs(st)
        tilted = tilted & ~el & ~torch.cat((el[:, 1:], torch.zeros_like(el[:, :1])), 1)
    if getattr(cfg, "dive_share", 0) > 0 or getattr(cfg, "ldl_share", 0) > 0 or getattr(cfg, "hg_share", 0) > 0:
        # a dive's five gates, a loop-de-loop's and every flat gate with its neighbours keep their pitch (flat or upright)
        tilted = tilted & ~dive_gates(st)
    if cfg.loop_share > 0:                      # a looped gate stays upright (both of its visits)
        ll = loop_legs(st)
        tilted = tilted & ~ll & ~torch.cat((ll[:, 1:], torch.zeros_like(ll[:, :1])), 1)
    m = math.radians(cfg.tilt_max_deg)
    if cfg.tilt_fixed:                          # pitch only, roll only or both, each exactly +-m
        kind = (u[..., 1] * 3).long()
        sgn = lambda x: torch.where(x < 0.5, -1.0, 1.0)
        pitch = torch.where(kind != 1, m * sgn(u[..., 2]), 0.0)
        roll = torch.where(kind != 0, m * sgn(u[..., 3]), 0.0)
    else:
        pitch, roll = m * (2 * u[..., 2] - 1), m * (2 * u[..., 3] - 1)
    pitch, roll = torch.where(tilted, pitch, st.gate_pitch), torch.where(tilted, roll, st.gate_roll)
    ext = frame_extent(pitch, roll, cfg)
    lead = cfg.tilt_lead * pitch.sin().abs() + 0.5                 # the lead lines of tilt_ok stay 0.5 m off the ground and ceiling
    lo = torch.maximum(ext + 0.05, lead)        # 5 cm under the frame, as an upright gate at the lowest height (1.0 m) has
    z = st.gate_pos[..., 2]
    z = torch.where(tilted, torch.minimum(torch.maximum(z, lo), torch.minimum(cfg.bounds_hi[2] - 0.3 - ext, cfg.bounds_hi[2] - lead)), z)
    gate_pos = torch.cat((st.gate_pos[..., :2], z[..., None]), -1)
    return type(st)(**{**vars(st), "gate_pos": gate_pos, "gate_pitch": pitch, "gate_roll": roll})


def tilt_ok(st, cfg):
    """(N,) feasibility of every tilted gate (module docstring); courses without tilted gates pass."""
    from .course import gate_axes
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    tilted = ((st.gate_pitch != 0) | (st.gate_roll != 0)) & ~dive_gates(st)     # a dive's flat gates have their own rules
    x = gate_axes(st.gate_yaw, st.gate_pitch, st.gate_roll)[0]                     # (N,G,3) pass directions
    g = st.gate_pos
    a = torch.cat((st.start_pos[:, None], g[:, :-1]), 1)                           # previous gate (or start)
    b = torch.cat((g[:, 1:], g[:, -1:]), 1)                                        # next gate (tilted gates are never the finish)
    L = cfg.tilt_lead
    cos_max = math.cos(math.radians(cfg.tilt_incidence_deg))
    ok = torch.ones(N, G, dtype=torch.bool, device=dev)
    for leg, sign in ((g - a, 1.0), (b - g, -1.0)):
        dist = leg.norm(dim=-1).clamp(min=1e-6)
        c = (leg * x).sum(-1) / dist
        ok &= c >= cos_max
        # turn by acos(c) onto the lead line within the rest of the leg: radius ~ D / (2 sin(theta / 2))
        D = (dist - L).clamp(min=1e-3)
        half = ((1 - c.clamp(-1, 1)) / 2).sqrt()                                   # sin(theta / 2)
        ok &= cfg.tilt_speed ** 2 * 2 * half <= cfg.tilt_accel * D
        lead = g - sign * L * x
        ok &= (lead[..., 2] >= 0.5) & (lead[..., 2] <= cfg.bounds_hi[2] - 0.5)
    return (ok | ~tilted).all(1)


def gate_tube_blocked(st, cfg):
    """(N,) True where an active obstacle reaches into a gate's opening tube: |x| <= gate_clear along the gate normal and
    |y| <= gate_half across, grown by the drone radius, at heights the opening spans."""
    G = st.gate_yaw.shape[1]
    real = (torch.arange(G, device=st.gate_yaw.device)[None] < st.n_gates[:, None])
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)
    R = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    zlo = torch.cat((torch.zeros_like(st.cyl_h), st.box_pos[..., 2] - st.box_half[..., 2]), 1)
    zhi = torch.cat((st.cyl_h, st.box_pos[..., 2] + st.box_half[..., 2]), 1)
    rel = xy[:, :, None] - st.gate_pos[:, None, :, :2]
    c, s = st.gate_yaw.cos()[:, None], st.gate_yaw.sin()[:, None]
    gx, gy = rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s
    wide, tall = cfg.gate_half, cfg.gate_half
    if cfg.tilt_share > 0 or getattr(cfg, "dive_share", 0) > 0 or getattr(cfg, "ldl_share", 0) > 0 or getattr(cfg, "hg_share", 0) > 0:      # tilted gates: the rolled opening is wider and taller, and the tube climbs or dives along x
        cp, sp, cr, sr = (f(a)[:, None] for a in (st.gate_pitch, st.gate_roll) for f in (torch.cos, torch.sin))
        wide = cfg.gate_half * (cr.abs() + sr.abs())
        tall = cfg.gate_half * (cr.abs() + sr.abs()) * cp + cfg.gate_clear * sp.abs()
    ox, oy = torch.relu(gx.abs() - cfg.gate_clear), torch.relu(gy.abs() - wide)
    near = ox * ox + oy * oy < (R[..., None] + cfg.drone_radius) ** 2
    gz = st.gate_pos[:, None, :, 2]
    level = (zlo[..., None] < gz + tall) & (zhi[..., None] > gz - tall)
    return (near & level & on[..., None] & real[:, None]).flatten(1).any(1)


def validate(st, cfg):
    """(ok (N,), reference result) for a batch of layouts: a route on every leg and no gate opening blocked."""
    from .refpath import reference
    ref = reference(st, inflate=cfg.ref_inflate, drone_radius=cfg.drone_radius, gate_half=cfg.gate_half,
                    inflate_min=cfg.ref_inflate_min or None)
    ok = (ref["blocked"] == 0) & ~gate_tube_blocked(st, cfg)
    if cfg.tilt_share > 0:
        ok = ok & tilt_ok(st, cfg)
    return ok, ref


def sample(tr, d):
    """Layouts for difficulties d (N,) from generator 2, all validated. Returns (state, thinned reference path, info: density class,
    elements and patterns per course, and the number of layouts rejected by validation)."""
    st, info = _chunk(tr, d)
    ok, ref = validate(st, tr.cfg)
    rejected = int((~ok).sum())
    for _ in range(40 if tr.cfg.tilt_share > 0 else 20):
        if bool(ok.all()):
            break
        st2, info2 = _chunk(tr, d)
        ok2, ref2 = validate(st2, tr.cfg)
        take = ok2 & ~ok
        m = lambda x: take.view(-1, *[1] * (x.dim() - 1))
        st = type(st)(**{k: torch.where(m(v), getattr(st2, k), v) for k, v in vars(st).items()})
        a, b = ref["path"], ref2["path"]
        if a.shape[2] != b.shape[2]:            # routes of different vertex counts: pad the shorter at the front, as Track.thin does
            K = max(a.shape[2], b.shape[2])
            pad = lambda x: torch.cat((x[:, :, :1].expand(-1, -1, K - x.shape[2], -1), x), 2)
            a, b = pad(a), pad(b)
        ref["path"] = torch.where(m(a), b, a)
        info = {k: torch.where(m(v), info2[k], v) for k, v in info.items()}
        ok = ok | ok2
    if not bool(ok.all()):
        raise RuntimeError(f"{int((~ok).sum())} layouts failed validation on every try")
    return st, tr.thin(ref["path"]), dict(info, rejected=rejected)


# ------------------------------------------------------------------ loop-de-loop (24 Dec 2026)
LDL_ALONG = (0.0, 1.0, 0.0, -1.0, 0.0)          # G1..G5 along the heading, in loop radii (plus the forward drift's j / 4)
LDL_UP = (0.0, 1.0, 2.0, 1.0, 0.0)              # ... and above G1, in radii


def ldl_ok(R, tw=4.0, max_rate=12.0, g=9.81):
    """The loop-de-loop's circle of radius R (m) is flyable: the circle of the three-gate loop with diameter 2 R (pl3_ok: at the
    bottom thrust gives the centripetal v^2 / R and holds up gravity, v <= sqrt((tw - 1) g R); pitch rate v / R <= max_rate; over the
    top, inverted, v^2 / R >= g). R = 1.6 m: v <= 6.86 m/s, 4.3 rad/s; R = 2.8 m: v <= 9.08 m/s, 3.2 rad/s (thrust-to-weight 4)."""
    return pl3_ok(2 * R, tw, max_rate, g)


def ldl_heights(z, R, cfg):
    """(z0, ok): centre height of G1 for a loop of radius R replacing a gate at height z: z kept where it fits, at least dive_floor
    (1.2 m: the frame bottom 0.24 m above the ground) and low enough that G3's frame top (2 R above, + outer half width) stays 0.1 m
    under the ceiling. ok: it fits."""
    top = cfg.bounds_hi[2] - 0.1 - (cfg.gate_half + cfg.gate_border) - 2 * R
    z0 = torch.minimum(torch.maximum(z, torch.full_like(z, cfg.dive_floor)), top)
    return z0, top >= cfg.dive_floor - 1e-6


def _ldl_build(st, cfg, k, R, lat, fwd, on):
    """The state with a loop-de-loop whose G1 is gate k (radius R, signed sideways drift lat, forward drift fwd), for the courses
    `on` (others unchanged), and whether each placement is legal (add_ldl)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    n = st.n_gates
    col = torch.arange(G, device=dev)[None]
    g = lambda x, i: x.gather(1, i.clamp(0, G - 1).view(N, 1, *[1] * (x.dim() - 2)).expand(N, 1, *x.shape[2:]))[:, 0]
    pk, yk, prev = g(st.gate_pos, k), g(st.gate_yaw, k), g(st.gate_pos, k - 1)
    prev = torch.where((k > 0)[:, None], prev, st.start_pos)
    f = torch.stack((yk.cos(), yk.sin()), 1)
    left = torch.stack((-yk.sin(), yk.cos()), 1)
    z0, hok = ldl_heights(pk[:, 2], R, cfg)
    # legs into G1, out of it and the one after must not belong to another element
    el = pl3_legs(st) | loop_legs(st) | dive_legs(st)
    ok = hok & ~g(el, k) & ~g(el, k + 1) & (~g(el, k + 2) | (k + 2 >= n))
    src = torch.where(on[:, None] & (col > k[:, None]), (col - 4).clamp(min=0), col)
    new_leg = on[:, None] & (col > k[:, None]) & (col <= k[:, None] + 4)

    def per_slot(per):
        sl = torch.arange(G * per, device=dev)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, new_leg.gather(1, leg)

    cs, cdead = per_slot(C)
    bs, bdead = per_slot(B)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            idx, dead = cs, cdead
        elif name.startswith("box_"):
            idx, dead = bs, bdead
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    n2 = n + 4 * on.long()
    out["n_gates"] = n2
    out["gate_last"] = (col == n2[:, None] - 1).float()
    pos, yaw, pitch = out["gate_pos"], out["gate_yaw"], out["gate_pitch"]
    epos = []
    for j in range(5):
        xy = pk[:, :2] + (LDL_ALONG[j] * R + fwd * j / 4)[:, None] * f + (lat * j / 4)[:, None] * left
        pj = torch.cat((xy, (z0 + LDL_UP[j] * R)[:, None]), 1)
        epos.append(pj)
        at = (on[:, None] & (col == k[:, None] + j))
        pos = torch.where(at[..., None], pj[:, None], pos)
        yaw = torch.where(at, yk[:, None] + (math.pi if j == 2 else 0.0), yaw)
        pitch = torch.where(at, (math.pi / 2, 0.0, -math.pi / 2)[j - 1] if j in (1, 3) else 0.0, pitch)
    el_cols = on[:, None] & (col >= k[:, None]) & (col <= k[:, None] + 4)
    out["gate_pos"], out["gate_yaw"], out["gate_pitch"] = pos, yaw, pitch
    out["gate_roll"] = torch.where(el_cols, 0.0, out["gate_roll"])
    # obstacles: none within 1.5 m (plan) of the footprint, 1 m beyond the gates' centres either way along and across
    a0, a1 = -R - 1.0, R + fwd + 1.0
    sd = torch.where(lat < 0, -1.0, 1.0)
    span = lat.abs()

    def clear(xy, Rr):
        rel = xy - pk[:, None, :2]
        ax = (rel * f[:, None]).sum(-1)
        ay = (rel * left[:, None]).sum(-1) * sd[:, None]
        ox = torch.relu(torch.maximum(a0[:, None] - ax, ax - a1[:, None]))
        oy = torch.relu(torch.maximum(-ay - 1.0, ay - span[:, None] - 1.0))
        return (ox * ox + oy * oy >= (Rr + 1.5) ** 2) | ~on[:, None]

    out["cyl_on"] = out["cyl_on"] & clear(out["cyl_xy"], out["cyl_r"])
    out["box_on"] = out["box_on"] & clear(out["box_pos"][..., :2], out["box_half"][..., :2].norm(dim=-1))
    new = _sync_centres(type(st)(**out))
    # legality: lead in and out, slopes, the exit leg's angle, the arena, other gates, other legs
    P = new.gate_pos
    lead = (pk[:, :2] - prev[:, :2]).norm(dim=-1)
    ok = ok & (lead >= cfg.ldl_lead) & ((z0 - prev[:, 2]).abs() <= 0.7 * lead)
    g5, nxt, ynext = epos[4], g(P, k + 5), g(new.gate_yaw, k + 5)
    ex = nxt[:, :2] - g5[:, :2]
    exl = ex.norm(dim=-1).clamp(min=1e-6)
    cos_in = (ex[:, 0] * ynext.cos() + ex[:, 1] * ynext.sin()) / exl
    ok = ok & (k + 5 < n2) & (exl >= cfg.ldl_lead) & (cos_in >= math.cos(math.radians(cfg.ldl_exit_deg))) & ((nxt[:, 2] - z0).abs() <= 0.7 * exl)
    real = col < n2[:, None]
    lo, hi = torch.tensor(cfg.bounds_lo[:2], device=dev) + 3, torch.tensor(cfg.bounds_hi[:2], device=dev) - 3
    ok = ok & (((P[..., :2] >= lo) & (P[..., :2] <= hi)).all(-1) | ~real).all(1)
    rel = P[..., :2] - pk[:, None, :2]
    ax, ay = (rel * f[:, None]).sum(-1), (rel * left[:, None]).sum(-1) * sd[:, None]
    dx = torch.relu(torch.maximum(-R[:, None] - ax, ax - R[:, None] - fwd[:, None]))
    dy = torch.relu(torch.maximum(-ay, ay - span[:, None]))
    ok = ok & ~(((dx * dx + dy * dy) < 9.0) & real & ~el_cols).any(1)              # other gates 3 m from the footprint
    pts = _leg_points(new)
    ex_leg = col == (k + 5)[:, None]
    fp = el_cols & (col > k[:, None])
    far = (col < k[:, None]) | ((col > (k + 5)[:, None]) & (col < n2[:, None]))
    into = col == k[:, None]
    rad = torch.full_like(R, 3.0)
    ok = ok & _apart(pts, ex_leg, far | into, [(g5[:, :2], rad), (pk[:, :2], rad), (nxt[:, :2], rad)], 3.0)
    ok = ok & _apart(pts, fp, far, [(pk[:, :2], rad)], 3.0)
    return new, ok


def add_ldl(st, cfg, gen):
    """Loop-de-loops on an ldl_share of the courses with four spare gate columns and no obstacle moving in plan (TrackCfg ldl_*): an
    inner gate k (not the first, not the finish) becomes G1 at its place and heading (height by ldl_heights) and four new gates
    follow at the loop's quarter points: G2 R ahead and R up, flat, flown upwards; G3 2 R up, facing back; G4 R behind and R up, flat,
    flown downwards; G5 at G1's height, drifted ldl_lat sideways and ldl_fwd forward (G2-G4 take 1/4, 1/2, 3/4 of both drifts). R from
    ldl_radius, each flyable by ldl_ok. Later gates keep their places (their columns move 4 on); the new legs have no obstacles;
    obstacles within 1.5 m of the footprint are switched off. A placement is legal (_ldl_build) if: the legs into G1, out of it and
    after the next gate belong to no other element; ldl_lead of plan distance from the gate before G1 and from G5 to the next gate, at
    most 70 % slope on both; the exit leg meets the next gate's heading within ldl_exit_deg; every element gate 3 m inside the arena
    walls; other gates 3 m from the footprint; the exit leg and the footprint 3 m from other legs. ldl_tries placements; a course
    where none is legal keeps none."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    T = cfg.ldl_tries
    u = torch.rand(N, 1 + 5 * T, generator=gen, device=dev)
    want = (u[:, 0] < cfg.ldl_share) & (n + 4 <= G) & (n >= 3) & ~_moving(st)
    has = torch.zeros_like(want)
    cur = st
    r0, r1 = cfg.ldl_radius
    for i in range(T):
        v = u[:, 1 + 5 * i: 6 + 5 * i]
        k = (1 + (v[:, 0] * (n - 2).clamp(min=1)).long()).clamp(max=G - 6)                 # 1 .. n - 2
        R = r0 + (r1 - r0) * v[:, 1]
        lat = (cfg.ldl_lat[0] + (cfg.ldl_lat[1] - cfg.ldl_lat[0]) * v[:, 2]) * torch.where(v[:, 3] < 0.5, 1.0, -1.0)
        fwd = cfg.ldl_fwd[0] + (cfg.ldl_fwd[1] - cfg.ldl_fwd[0]) * v[:, 4]
        on = want & ~has
        if not bool(on.any()):
            break
        new, ok = _ldl_build(st, cfg, k, R, lat, fwd, on)
        ok = ok & torch.tensor([ldl_ok(float(r)) for r in R.tolist()], device=dev)
        take = on & ok
        m = lambda x: take.view(-1, *[1] * (x.dim() - 1))
        cur = type(st)(**{name: torch.where(m(x), getattr(new, name), x) for name, x in vars(cur).items()})
        has = has | take
    return cur


# ------------------------------------------------------------------ horizontal gates (24 Dec 2026)
def hgate_ok(room, tw=4.0, max_rate=12.0, g=9.81):
    """A horizontal gate with `room` metres of vertical space on each side is flyable: the quarter turn from level flight to straight
    up (or down) and back, radius room, at thrust-to-weight tw: v <= sqrt((tw - 1) g room) (thrust gives the centripetal and holds up
    gravity where they add, as pl3_speed), pitch rate v / room <= max_rate. room = 1.5 m: v <= 6.65 m/s, 4.4 rad/s."""
    v = ((tw - 1) * g * room) ** 0.5
    return v / room <= max_rate and v > 0


def add_hgate(st, cfg, gen):
    """Horizontal gates on an hg_share of the courses without obstacles moving in plan (TrackCfg hg_*), version 2 (25 Dec 2026).
    Each eligible gate (real, not the finish, upright, in no element, plan distance hg_lead from the gates before and after, the next
    gate upright and in no element either) is turned flat with chance hg_gates, at most hg_max per course and never two in a row (nor
    a horizontal gate right after one: its height was set by the one before): pitch +90 deg (flown climbing; chance hg_climb) or
    -90 deg (diving), yaw the heading of the leg into it (plan), roll 0, plan position unchanged.
    Geometry (hgate_geometry): the approach height is the previous gate's height (or the start's); the gate stands r = hg_rise above
    it (climbing) or below it (diving), the radius of the quarter turn from level flight into the vertical pass; the next gate is
    moved to the exit level, r beyond the gate, where the drone levels out after a second quarter turn. A direction whose lowest or
    highest point (pull-out / top of the exit turn, plus 0.7 m) leaves the arena falls back to the other direction, else the gate
    stays upright, as it does when a leg into or out of the moved gates would climb or drop more than 70 % of its plan length.
    Obstacles within hg_turn + 1 m (plan) of the outer frame edge of the horizontal gate or of the moved next gate are switched off."""
    assert hgate_ok(cfg.hg_turn) and cfg.hg_rise[0] >= cfg.hg_turn, "hg_turn too small for the rate limit, or hg_rise under it"
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    u = torch.rand(N, 2 + 3 * G, generator=gen, device=dev)
    col = torch.arange(G, device=dev)[None]
    real = col < n[:, None]
    el = pl3_legs(st) | loop_legs(st) | dive_legs(st)
    elem = el | torch.cat((el[:, 1:], torch.zeros_like(el[:, :1])), 1)
    P = st.gate_pos
    upright = (st.gate_pitch.abs() < 1e-6) & (st.gate_roll.abs() < 1e-6)
    nb = lambda x, fill: torch.cat((x[:, 1:], torch.full_like(x[:, :1], fill)), 1)      # value at gate j+1
    course = (u[:, 0] < cfg.hg_share) & ~_moving(st)
    r = cfg.hg_rise[0] + (cfg.hg_rise[1] - cfg.hg_rise[0]) * u[:, 2 + 2 * G:]
    pref = u[:, 2:2 + G] < cfg.hg_climb
    take, cnt = [], torch.zeros(N, dtype=torch.long, device=dev)
    pos, climb = P.clone(), torch.zeros(N, G, dtype=torch.bool, device=dev)
    zlo, zhi = 0.7, cfg.bounds_hi[2] - 0.7
    for j in range(G - 1):
        prev = st.start_pos if j == 0 else pos[:, j - 1]
        zin = prev[:, 2]
        lin = (pos[:, j, :2] - prev[:, :2]).norm(dim=-1)
        lout = (pos[:, j + 1, :2] - pos[:, j, :2]).norm(dim=-1)
        after = pos[:, j + 2] if j + 2 < G else pos[:, j + 1]
        l2 = (after[:, :2] - pos[:, j + 1, :2]).norm(dim=-1)
        rj = r[:, j]
        up_ok = zin + 2 * rj <= zhi
        dn_ok = zin - 2 * rj >= zlo
        c = torch.where(pref[:, j], up_ok, ~dn_ok & up_ok)          # preferred direction, else the other one if it fits
        fits = up_ok | dn_ok
        s = torch.where(c, 1.0, -1.0)
        zg, zx = zin + s * rj, zin + 2 * s * rj
        last_next = j + 1 >= n - 1                                  # the next gate is the finish: no leg after it to check
        slope = (rj <= 0.7 * lin) & ((zx - zg).abs() <= 0.7 * lout) & (last_next | ((after[:, 2] - zx).abs() <= 0.7 * l2))
        t = (course & real[:, j] & (j < n - 1) & ~elem[:, j] & ~elem[:, j + 1] & upright[:, j] & upright[:, j + 1]
             & (lin >= cfg.hg_lead) & (lout >= cfg.hg_lead) & fits & slope & (u[:, 2 + G + j] < cfg.hg_gates)
             & (cnt < cfg.hg_max) & (~take[-1] if take else True) & (~take[-2] if len(take) > 1 else True))
        take.append(t)
        cnt = cnt + t.long()
        climb[:, j] = c
        pos[:, j, 2] = torch.where(t, zg, pos[:, j, 2])
        pos[:, j + 1, 2] = torch.where(t, zx, pos[:, j + 1, 2])
    take.append(torch.zeros_like(take[0]))
    take = torch.stack(take, 1)
    moved = torch.cat((torch.zeros_like(take[:, :1]), take[:, :-1]), 1)
    prevxy = torch.cat((st.start_pos[:, None, :2], P[:, :-1, :2]), 1)
    d = P[..., :2] - prevxy
    yaw = torch.where(take, torch.atan2(d[..., 1], d[..., 0]), st.gate_yaw)
    pitch = torch.where(take, torch.where(climb, math.pi / 2, -math.pi / 2), st.gate_pitch)
    roll = torch.where(take, 0.0, st.gate_roll)
    reach = cfg.gate_half + cfg.gate_border + cfg.hg_turn + 1.0
    near = take | moved

    def clear(xy, R):
        dd = (xy[:, :, None] - P[:, None, :, :2]).norm(dim=-1) - R[..., None]           # (N,S,G)
        return ~((dd < reach) & near[:, None]).any(-1)

    out = dict(vars(st), gate_pos=pos, gate_yaw=yaw, gate_pitch=pitch, gate_roll=roll)
    out["cyl_on"] = st.cyl_on & clear(st.cyl_xy, st.cyl_r)
    out["box_on"] = st.box_on & clear(st.box_pos[..., :2], st.box_half[..., :2].norm(dim=-1))
    return type(st)(**out)


def hgate_geometry(st):
    """Per horizontal gate (track.hgates; others NaN), (N,G) each: rise = (gate height - approach height) along the pass direction
    (the quarter turn's radius), exit = (next gate height - gate height) along it, lead_in / lead_out = plan distance to the gates
    before / after, vmax = the fastest pass the turn radius allows (hgate_ok's formula at thrust-to-weight 4)."""
    from .track import hgates
    h = hgates(st)
    P = st.gate_pos
    prev = torch.cat((st.start_pos[:, None], P[:, :-1]), 1)
    nxt = torch.cat((P[:, 1:], P[:, -1:]), 1)
    s = torch.where(st.gate_pitch > 0, 1.0, -1.0)
    nan = torch.full_like(s, float("nan"))
    f = lambda x: torch.where(h, x, nan)
    rise = (P[..., 2] - prev[..., 2]) * s
    return dict(rise=f(rise), exit=f((nxt[..., 2] - P[..., 2]) * s), lead_in=f((P[..., :2] - prev[..., :2]).norm(dim=-1)),
                lead_out=f((nxt[..., :2] - P[..., :2]).norm(dim=-1)), vmax=f((3 * 9.81 * rise.clamp(min=0)).sqrt()))


# ------------------------------------------------------------------ bobbing blocks and sliding gates (24 Dec 2026)
def add_vmotion(st, cfg, gen):
    """Bobbing blocks on a vmove_share of the courses: a vmove_frac of the floating boxes (bottom above 0.5 m) that do not move in plan
    move up and down, z(t) = cz + a sin(w t + phase), a from vmove_amp capped so the bottom stays 0.3 m above the ground and the top
    0.2 m under the ceiling (a box whose cap is under 0.15 m stays still), peak speed a w from vmove_speed, random phase. The plan
    position does not change, so every placement rule (all plan-view) holds at every instant. Returns a MovingTrackState."""
    st = as_moving(st)
    N, S = st.box_yaw.shape
    dev = st.box_yaw.device
    u = torch.rand(N, 1 + 4 * S, generator=gen, device=dev)
    ur = u[:, 1:].view(N, S, 4)
    zc, hz = st.box_pos[..., 2], st.box_half[..., 2]
    bot, top = zc - hz, zc + hz
    still = st.box_mv[..., :2].abs().sum(-1) == 0
    bob = (u[:, :1] < cfg.vmove_share) & st.box_on & (bot > 0.5) & still & (ur[..., 0] < cfg.vmove_frac)
    a = cfg.vmove_amp[0] + (cfg.vmove_amp[1] - cfg.vmove_amp[0]) * ur[..., 1]
    a = torch.minimum(a, torch.minimum(bot - 0.3, cfg.bounds_hi[2] - 0.2 - top))
    bob = bob & (a >= 0.15)
    speed = cfg.vmove_speed[0] + (cfg.vmove_speed[1] - cfg.vmove_speed[0]) * ur[..., 2]
    w = speed / a.clamp(min=0.15)
    ph = 2 * math.pi * ur[..., 3]
    zmv = torch.stack((torch.where(bob, a, 0.0), torch.where(bob, w, 0.0), torch.where(bob, ph, 0.0)), -1)
    zmv = torch.where(bob[..., None], zmv, st.box_zmv)
    cz = torch.where(bob, zc, st.box_cz)
    z = torch.where(bob, cz + zmv[..., 0] * zmv[..., 2].sin(), zc)
    return MovingTrackState(**{**vars(st), "box_cz": cz, "box_zmv": zmv, "box_pos": torch.cat((st.box_pos[..., :2], z[..., None]), -1)})


def add_gate_motion(st, cfg, gen):
    """Sliding gates on an mg_share of the courses whose obstacles do not move in plan: each eligible gate (real, not the finish,
    upright, in no element and not next to one) slides with chance mg_gates, up and down (chance mg_vert) or sideways along its
    opening's left edge, centre(t) = c + a d sin(w t + phase), travel 2 a from mg_travel, period 2 pi / w from mg_period, random phase,
    no rotation. Amplitude caps: up and down, the frame stays 0.1 m above the ground and under the ceiling; sideways, for every obstacle
    (bounding circle R, plan), the frame's swept segment keeps R + outer + 0.6 m and the swept approach / exit corridor (gate_clear m
    either side of the plane, as wide as the travel) keeps R + 0.8 m. A cap under 0.25 m (0.5 m of travel) on the chosen axis falls back
    to the other axis, then to standing still. Returns a MovingTrackState."""
    st = as_moving(st)
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    n = st.n_gates
    u = torch.rand(N, 1 + 5 * G, generator=gen, device=dev)
    ur = u[:, 1:].view(N, G, 5)
    col = torch.arange(G, device=dev)[None]
    el = pl3_legs(st) | loop_legs(st) | dive_legs(st)
    elem = el | torch.cat((el[:, 1:], torch.zeros_like(el[:, :1])), 1)
    near = elem | torch.cat((torch.zeros_like(elem[:, :1]), elem[:, :-1]), 1) | torch.cat((elem[:, 1:], torch.zeros_like(elem[:, :1])), 1)
    upright = (st.gate_pitch.abs() < 1e-6) & (st.gate_roll.abs() < 1e-6)
    cand = ((u[:, :1] < cfg.mg_share) & ~_moving(st)[:, None] & (col < n[:, None] - 1) & ~near & upright & (ur[..., 0] < cfg.mg_gates))
    a = (cfg.mg_travel[0] + (cfg.mg_travel[1] - cfg.mg_travel[0]) * ur[..., 1]) / 2
    w = 2 * math.pi / (cfg.mg_period[0] + (cfg.mg_period[1] - cfg.mg_period[0]) * ur[..., 2])
    ph = 2 * math.pi * ur[..., 3]
    vert = ur[..., 4] < cfg.mg_vert
    outer = cfg.gate_half + cfg.gate_border
    zc = st.gate_pos[..., 2]
    cap_v = torch.minimum(zc - outer - 0.1, cfg.bounds_hi[2] - 0.1 - outer - zc)
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)
    R = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    rel = xy[:, None] - st.gate_pos[:, :, None, :2]                                  # (N,G,S,2)
    cy, sy = st.gate_yaw.cos()[..., None], st.gate_yaw.sin()[..., None]
    ox, oy = (rel[..., 0] * cy + rel[..., 1] * sy).abs(), (rel[..., 1] * cy - rel[..., 0] * sy).abs()
    inf = torch.full_like(ox, 1e9)
    ds = R[:, None] + outer + 0.6
    cap_s = torch.where(ox < ds, oy - (ds * ds - ox * ox).clamp(min=0).sqrt(), inf)
    dc = R[:, None] + 0.8
    ax = ox - cfg.gate_clear
    cap_c = torch.where(ax <= 0, oy - dc, torch.where(ax < dc, oy - (dc * dc - ax * ax).clamp(min=0).sqrt(), inf))
    cap_l = torch.where(on[:, None], torch.minimum(cap_s, cap_c), inf).amin(-1)
    av, al = torch.minimum(a, cap_v), torch.minimum(a, cap_l)
    use_v = cand & ((vert & (av >= 0.25)) | (~vert & (al < 0.25) & (av >= 0.25)))
    use_l = cand & ~use_v & (al >= 0.25)
    amp = torch.where(use_v, av, torch.where(use_l, al, 0.0))
    z0 = torch.zeros_like(cy[..., 0])
    d = torch.where(use_v[..., None], torch.stack((z0, z0, torch.ones_like(z0)), -1), torch.stack((-sy[..., 0], cy[..., 0], z0), -1))
    slide = use_v | use_l
    mv = torch.cat((amp[..., None] * d, torch.where(slide, w, 0.0)[..., None], torch.where(slide, ph, 0.0)[..., None]), -1)
    mv = torch.where(slide[..., None], mv, st.gate_mv)
    c = torch.where(slide[..., None], st.gate_pos, st.gate_c)
    pos = torch.where(slide[..., None], c + mv[..., :3] * mv[..., 4:5].sin(), st.gate_pos)
    return MovingTrackState(**{**vars(st), "gate_c": c, "gate_mv": mv, "gate_pos": pos})


# ------------------------------------------------------------------ moving obstacles
def add_motion(st: TrackState, cfg, gen, T=8) -> MovingTrackState:
    """Give a move_share of the courses moving obstacles (module docstring). Static courses come back as MovingTrackState
    with zero amplitudes, so that every course of a batch has the same type."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    C, B = per_leg(st)
    rand = lambda *s: torch.rand(N, *s, generator=gen, device=dev)
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)                       # (N,S,2): cylinders, then boxes
    R = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    S = xy.shape[1]
    own = torch.cat((torch.arange(C * G, device=dev) // C, torch.arange(B * G, device=dev) // B))
    course = rand() < cfg.move_share
    moves = on & course[:, None] & (rand(S) < cfg.move_frac)
    # candidate amplitudes, largest first, and directions
    amp = (cfg.move_amp[0] + (cfg.move_amp[1] - cfg.move_amp[0]) * rand(S, T)).sort(-1, descending=True).values
    th = math.pi * rand(S, T)
    dirn = torch.stack((th.cos(), th.sin()), -1)                              # (N,S,T,2)
    speed = cfg.move_speed[0] + (cfg.move_speed[1] - cfg.move_speed[0]) * rand(S)
    phase = 2 * math.pi * rand(S)
    # fixed geometry
    real = torch.arange(G, device=dev)[None] < st.n_gates[:, None]
    gp, gy = st.gate_pos[..., :2], st.gate_yaw
    gn = torch.stack((gy.cos(), gy.sin()), -1)
    c0, c1 = gp - cfg.move_keep * gn, gp + cfg.move_keep * gn                 # corridor segments (N,G,2)
    frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
    la = torch.cat((st.start_pos[:, None, :2], gp[:, :-1]), 1)                # straight legs
    lo = torch.tensor(cfg.bounds_lo[:2], device=dev)
    hi = torch.tensor(cfg.bounds_hi[:2], device=dev)
    a_vec = torch.zeros(N, S, 2, device=dev)
    rows = None
    if use_fused(dev):          # only courses with a moving obstacle can get one: run the per-obstacle search on those rows only
        rows = torch.nonzero(moves.any(1))[:, 0]            # (one sync, at layout time); every row's result is unchanged
        full = (xy, R, on, amp, dirn, real, gp, c0, c1, la, moves, st.start_pos, own)
        xy, R, on, amp, dirn, real, gp, c0, c1, la, moves, start_pos = (x.index_select(0, rows) for x in full[:-1])
        a_full, a_vec = a_vec, a_vec.index_select(0, rows)
    else:
        start_pos = st.start_pos
    slots = range(S) if rows is None else torch.nonzero(moves.any(0))[:, 0].tolist()   # an obstacle no course moves stays put
    for i in slots:
        Ri = R[:, i, None]
        e0 = xy[:, i, None] - amp[:, i, :, None] * dirn[:, i]                 # (N,T,2)
        e1 = xy[:, i, None] + amp[:, i, :, None] * dirn[:, i]
        ok = ((e0 - Ri[..., None] - cfg.min_gap >= lo) & (e1 - Ri[..., None] - cfg.min_gap >= lo)
              & (e0 + Ri[..., None] + cfg.min_gap <= hi) & (e1 + Ri[..., None] + cfg.min_gap <= hi)).all(-1)
        E0, E1 = e0[:, :, None], e1[:, :, None]                               # (N,T,1,2)
        corr = seg_seg(E0, E1, c0[:, None], c1[:, None]) >= Ri[..., None] + cfg.corridor_half
        fr = point_seg(gp[:, None], E0, E1) >= Ri[..., None] + frame
        ok &= ((corr & fr) | ~real[:, None]).all(-1)
        ok &= point_seg(start_pos[:, None, :2], e0, e1) >= Ri + cfg.start_clear
        dl = seg_seg(E0, E1, la[:, None], gp[:, None]) >= Ri[..., None] + 1.7
        other_leg = real & (torch.arange(G, device=dev)[None] != own[i])
        ok &= (dl | ~other_leg[:, None]).all(-1)
        q0, q1 = xy - a_vec, xy + a_vec                                       # every other obstacle's current swept segment
        sep = seg_seg(E0, E1, q0[:, None], q1[:, None]) >= Ri[..., None] + R[:, None] + cfg.min_gap
        others = on & (torch.arange(S, device=dev) != i)[None]
        ok &= (sep | ~others[:, None]).all(-1)
        ok &= moves[:, i, None]
        j = ok.float().argmax(1)
        pick = ok.any(1)
        av = amp[:, i].gather(1, j[:, None])[:, 0, None] * dirn[:, i].gather(1, j[:, None, None].expand(-1, 1, 2))[:, 0]
        a_vec[:, i] = torch.where(pick[:, None], av, 0.0)
    if rows is not None:
        a_vec = a_full.index_copy(0, rows, a_vec)
    mag = a_vec.norm(dim=-1)
    w = torch.where(mag > 0, speed / mag.clamp(min=1e-6), 0.0)
    mv = torch.cat((a_vec, w[..., None], torch.where(mag > 0, phase, 0.0)[..., None]), -1)
    out = as_moving(st)
    out = MovingTrackState(**{**vars(out), "cyl_c": st.cyl_xy, "box_c": st.box_pos[..., :2],
                              "cyl_mv": mv[:, :C * G], "box_mv": mv[:, C * G:]})
    cxy, _ = motion_at(out.cyl_c, out.cyl_mv, 0.0)
    bxy, _ = motion_at(out.box_c, out.box_mv, 0.0)
    out.cyl_xy, out.box_pos = cxy, torch.cat((bxy, st.box_pos[..., 2:]), -1)
    return out
