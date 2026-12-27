"""Gates side by side where only the right one counts: crossover pairs and decoys (TrackCfg.pair_p, decoy_p).

Purpose: a camera student can only tell such gates apart by their numbers (and, where the track has them, the flashing LEDs
of the next gate), so courses with them teach it that these cues matter. The privileged teacher always knows the next gate.

* Crossover pair. An earlier gate i (i >= pair_from) and a later gate j > i of the same course: gate j is moved to stand
  beside gate i, so the course comes back later and flies through it. With probability pair_next j = i + 1 (the hardest
  case: the very next gate stands beside the one just flown). Both are ordinary gates of the sequence.
* Decoy. A gate that is never in the sequence (a column >= n_gates, TrackState.decoy_num > 0), beside a real gate k, showing
  a wrong number: with probability decoy_plausible the number after k's own (k + 2: one past the target when k is next) or
  before it (k), otherwise a random wrong number in 1 .. n_gates + 2. It is drawn exactly like a real gate.
* Placement, both kinds: beside (left or right, comp_gap metres between the frames) or, with probability comp_stack, above or
  below (comp_stack_gap metres, room for the number board); facing the same way or (comp_flip) the opposite way, with
  +-comp_yaw_deg jitter. The pair is recorded in TrackState.mate (each gate's companion column, -1 none). At most one
  companion per gate. Obstacles too close to a new frame or in its approach / exit corridor are switched off.
* Solid. Companion frames are collision objects (Track.check tests the nearest two gates) and flying through any gate but
  the next is WRONG_GATE (course.py, crossover mode). The teacher sees companion frames as floating boxes in its box slots
  (Track._frames_into_boxes).

Validation (every candidate; where none of comp_tries validates, the course keeps fewer companions):
1. The new gate lies inside the arena, its opening 0.6 m or more above the ground.
2. No gate's approach / exit tube (gate_clear metres either way, opening + drone radius) overlaps another gate's frame, and
   frames that are not mates keep 1 m apart.
3. Every leg that touches a moved gate or a gate with a new companion gets a facing-aware route: straight out of the previous
   gate for gate_clear metres, the shortest plan-view route (refpath.shortest) around the obstacles and around every gate
   frame (whole frames, opening included, so the route can fly through no gate), straight into the next gate for gate_clear
   metres. It must exist, clear every obstacle (height rule of refpath) and frame by half the margin, stay in the arena, and
   obey the miss rules of the next gate: no forward crossing of its plane within miss_lateral of it except through the
   opening, never more than miss_overshoot - 0.5 m behind it (unless the partner exemption of course.py applies).
4. Every other leg's route (the reference route if known, else the straight line) keeps 0.5 m from the new frames.
The routes found in 3 are returned for Track.ref, so route inputs and the cross-track reward follow the real line.
Plan view only, as refpath: heights of the frames are not used to fly over or under them, which is on the safe side.
Moving courses (MovingTrackState with motion) get no companions.
"""
from __future__ import annotations

import math

import torch

from .refpath import _poly_box, _poly_disc, _seg_disc, _seg_rect, shortest
from .track import MovingTrackState, TrackState

KR = 24          # points per returned leg route
V = 8            # polygon corners for routing
KO, KF = 8, 4    # nearest obstacle slots and frames considered per leg route (the found route is then checked against all)
CHUNK = 256                     # legs per refpath.shortest call in leg_routes (64: 4x slower bank renewals; ~1 GB per call)


def _rot(v, yaw):
    """Plan-view vectors v (...,2) into frames of heading yaw (...)."""
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s), -1)


def _rects_overlap(c1, h1, y1, c2, h2, y2):
    """Separating-axis test of plan-view rectangles (centres (...,2), half extents (...,2), yaws (...)) -> (...) bool."""
    out = torch.ones(c1.shape[:-1], dtype=torch.bool, device=c1.device)
    d = c2 - c1
    for yaw in (y1, y2):
        for k in range(2):
            ax = torch.stack((yaw.cos(), yaw.sin()), -1) if k == 0 else torch.stack((-yaw.sin(), yaw.cos()), -1)
            r1 = (h1[..., 0] * (ax * torch.stack((y1.cos(), y1.sin()), -1)).sum(-1).abs()
                  + h1[..., 1] * (ax * torch.stack((-y1.sin(), y1.cos()), -1)).sum(-1).abs())
            r2 = (h2[..., 0] * (ax * torch.stack((y2.cos(), y2.sin()), -1)).sum(-1).abs()
                  + h2[..., 1] * (ax * torch.stack((-y2.sin(), y2.cos()), -1)).sum(-1).abs())
            out = out & ((d * ax).sum(-1).abs() < r1 + r2)
    return out


def _seg_to_rect(a, b, c, half, yaw):
    """Plan distance from segments a-b to yawed rectangles (centre c, half (...,2), yaw), all broadcast."""
    return _seg_rect(_rot(a - c, yaw), _rot(b - c, yaw), half)


def _place(st, cfg, base, sel, rand):
    """Pose of a companion beside gate `base` (N,) where sel: pos (N,3), yaw (N,), ok (N,), kind (N,) 0 side 1 stacked, flip."""
    outer = cfg.gate_half + cfg.gate_border
    u = rand(7)
    bp = st.gate_pos.gather(1, base[:, None, None].expand(-1, 1, 3))[:, 0]
    by = st.gate_yaw.gather(1, base[:, None])[:, 0]
    jit = math.radians(cfg.comp_yaw_deg) * (2 * u[:, 0] - 1)
    flip = u[:, 1] < cfg.comp_flip
    yaw = by + torch.where(flip, math.pi, 0.0) + jit
    stack = u[:, 2] < cfg.comp_stack
    sign = torch.where(u[:, 3] < 0.5, -1.0, 1.0)
    gap_side = cfg.comp_gap[0] + (cfg.comp_gap[1] - cfg.comp_gap[0]) * u[:, 4]
    gap_stack = cfg.comp_stack_gap[0] + (cfg.comp_stack_gap[1] - cfg.comp_stack_gap[0]) * u[:, 4]
    lat = torch.stack((-by.sin(), by.cos()), -1)
    side = (2 * outer + gap_side + outer * jit.sin().abs())[:, None] * sign[:, None] * lat
    pos = torch.where(stack[:, None], bp + torch.stack((torch.zeros_like(sign), torch.zeros_like(sign), sign * (2 * outer + gap_stack)), -1),
                      torch.cat((bp[:, :2] + side, bp[:, 2:]), 1))
    yaw = torch.where(stack, by + torch.where(flip, math.pi, 0.0), yaw)       # stacked frames share the plane
    lo = torch.tensor(cfg.bounds_lo, device=bp.device)
    hi = torch.tensor(cfg.bounds_hi, device=bp.device)
    ok = sel & (pos[:, 2] - cfg.gate_half >= 0.6) & (pos[:, 2] + outer <= hi[2] - 0.5)
    ok &= ((pos[:, :2] - outer - 1.0 >= lo[:2]) & (pos[:, :2] + outer + 1.0 <= hi[:2])).all(-1)
    return pos, torch.remainder(yaw + math.pi, 2 * math.pi) - math.pi, ok, stack, flip


def _clear_obstacles(st, cfg, cols):
    """Switch off obstacles too close to the frames or in the corridors of gate columns cols (N,K) (generator rules)."""
    frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
    gp = st.gate_pos.gather(1, cols[..., None].expand(-1, -1, 3))
    gy = st.gate_yaw.gather(1, cols)

    def bad(xy, R, zlo, zhi):
        rel = _rot(xy[:, :, None] - gp[:, None, :, :2], gy[:, None])              # (N,S,K,2)
        over = torch.relu(rel[..., 0].abs() - cfg.gate_clear)
        b = (over * over + rel[..., 1] ** 2 < (R[..., None] + cfg.corridor_half) ** 2) | (rel.square().sum(-1) < (R[..., None] + frame) ** 2)
        lvl = (zlo[..., None] < gp[:, None, :, 2] + frame) & (zhi[..., None] > gp[:, None, :, 2] - frame)
        return (b & lvl).any(-1)
    cyl_off = bad(st.cyl_xy, st.cyl_r, torch.zeros_like(st.cyl_h), st.cyl_h)
    box_off = bad(st.box_pos[..., :2], st.box_half[..., :2].norm(dim=-1), st.box_pos[..., 2] - st.box_half[..., 2],
                  st.box_pos[..., 2] + st.box_half[..., 2])
    return st.cyl_on & ~cyl_off, st.box_on & ~box_off


def _with(st, **kw):
    return type(st)(**{**vars(st), **kw})


def _straight(st):
    """(N,G,KR,2) straight gate-to-gate legs (start for leg 0), the route of every leg when no reference is known."""
    g = st.gate_pos[..., :2]
    a = torch.cat((st.start_pos[:, None, :2], g[:, :-1]), 1)
    t = torch.linspace(0, 1, KR, device=g.device)[:, None]
    return a[:, :, None] + t * (g - a)[:, :, None]


def _fit(path):
    """Polylines (B,K,2) -> (B,KR,2): padded at the front with the first point, or thinned evenly."""
    K = path.shape[1]
    if K > KR:
        return path[:, torch.linspace(0, K - 1, KR, device=path.device).round().long()]
    return torch.cat((path[:, :1].expand(-1, KR - K, -1), path), 1)


def frames(st, cfg):
    """Every gate frame present (real gates and decoys): centre (N,G,3), yaw (N,G), present (N,G)."""
    G = st.gate_yaw.shape[1]
    real = torch.arange(G, device=st.gate_yaw.device)[None] < st.n_gates[:, None]
    return st.gate_pos, st.gate_yaw, real | (st.decoy_num > 0)


def _blocked_fast(a, b, poly, pon, tol=1e-4):
    """refpath._blocked (same rule and result up to float rounding) with the projections onto the edge normals taken per point,
    (B,M,O,V), and only differenced on the (B,M,M,O,V) grid: about 3x less memory traffic, which dominates bank renewals."""
    e0 = poly
    d = e0.roll(-1, dims=2) - e0
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    pe = (e0 * n).sum(-1)                                                               # (B,O,V)
    pa = torch.einsum("bmk,bovk->bmov", a, n)
    pb = torch.einsum("bmk,bovk->bmov", b, n)
    c0 = (pa - pe[:, None])[:, :, None]                                                 # (B,M,1,O,V)
    c1 = pb[:, None] - pa[:, :, None]                                                   # (B,M,M,O,V)
    z = c1 == 0
    lim = (-tol - c0) / torch.where(z, 1.0, c1)
    upper = torch.where(c1 > 0, lim, 2.0).amin(-1).clamp(max=1.0)
    lower = torch.where(c1 < 0, lim, -2.0).amax(-1).clamp(min=0.0)
    never = (z & (c0 >= -tol)).any(-1)
    return ((upper - lower > 1e-6) & ~never & pon[:, None, None]).any(-1)


def leg_routes(st, cfg, rows, legs):
    """Facing-aware routes of legs `legs` (B,) of courses `rows` (B,) (module docstring, 3). Returns ok (B,) and the
    polylines (B,KR,2) from the previous gate's opening (or the start) to the next gate's opening.
    The batch is padded to a multiple of CHUNK (repeating the first leg): on MPS every new tensor shape costs a kernel
    compile, and the number of legs differs at every call, which made bank renewals ~10x slower."""
    B0 = rows.shape[0]
    pad = -B0 % CHUNK
    if pad:
        rows, legs = torch.cat((rows, rows[:1].expand(pad))), torch.cat((legs, legs[:1].expand(pad)))
    ok, full = _leg_routes(st, cfg, rows, legs)
    return ok[:B0], full[:B0]


def _leg_routes(st, cfg, rows, legs):
    dev = st.gate_pos.device
    infl, r = cfg.ref_inflate, cfg.drone_radius
    outer = cfg.gate_half + cfg.gate_border
    sub = lambda x: x.index_select(0, rows)
    gp, gy = sub(st.gate_pos), sub(st.gate_yaw)
    gpos, gyaw, present = frames(st, cfg)
    gpos, gyaw, present = sub(gpos), sub(gyaw), sub(present)
    B = rows.shape[0]
    ar = torch.arange(B, device=dev)
    tgt, tyaw = gp[ar, legs], gy[ar, legs]
    has_prev = legs > 0
    pk = (legs - 1).clamp(min=0)
    prev, pyaw = gp[ar, pk], gy[ar, pk]
    nrm = lambda y: torch.stack((y.cos(), y.sin()), -1)
    start = sub(st.start_pos)
    P0 = torch.where(has_prev[:, None], prev[:, :2], start[:, :2])
    A = torch.where(has_prev[:, None], prev[:, :2] + cfg.gate_clear * nrm(pyaw), start[:, :2])
    Bq = tgt[:, :2] - cfg.gate_clear * nrm(tyaw)
    za = torch.where(has_prev, prev[:, 2], start[:, 2])
    zmin, zmax = torch.minimum(za, tgt[:, 2]), torch.maximum(za, tgt[:, 2])
    # obstacles (all slots), height rule of refpath
    from .refpath import obstacle_polygons
    sst = type(st)(**{k: sub(v) for k, v in vars(st).items()})
    poly, on, zlo, zhi, oinf = obstacle_polygons(sst, infl, V, cfg.ref_inflate_min or None)     # (B,S,V,2)
    on = on & (zlo - oinf < zmax[:, None]) & (zhi + oinf > zmin[:, None])
    cen = poly.mean(2)
    from .coursegen import point_seg
    dist = point_seg(cen, A[:, None], Bq[:, None])
    k = min(KO, poly.shape[1])
    oi = torch.where(on, dist, math.inf).topk(k, largest=False).indices
    opoly = poly.gather(1, oi[..., None, None].expand(-1, -1, V, 2))
    oon = on.gather(1, oi)
    # frames
    fh = torch.tensor([cfg.gate_depth / 2, outer], device=dev).expand(B, gpos.shape[1], 2)
    fpoly = _poly_box(gpos[..., :2], fh, gyaw, infl, V)
    fdist = point_seg(gpos[..., :2], A[:, None], Bq[:, None])
    kf = min(KF, gpos.shape[1])
    fi = torch.where(present, fdist, math.inf).topk(kf, largest=False).indices
    fpoly = fpoly.gather(1, fi[..., None, None].expand(-1, -1, V, 2))
    fon = present.gather(1, fi)
    poly_all, pon = torch.cat((opoly, fpoly), 1), torch.cat((oon, fon), 1)
    o = A[:, None]                                                     # local origin keeps float32 exact
    paths, oks = [], []
    chunk = CHUNK
    for c in range(0, B, chunk):
        s = slice(c, c + chunk)
        cost, pts = shortest((A[s] - o[s, 0])[:, None], (Bq[s] - o[s, 0])[:, None], poly_all[s] - o[s, None], pon[s], blocked=_blocked_fast,
                             check_every=12)
        oks.append(torch.isfinite(cost[:, 0, 0]))
        paths.append(_fit(pts[:, 0, 0] + o[s]))
    ok = torch.cat(oks)
    route = torch.cat(paths)                                           # (B,KR,2) from A to Bq
    full = torch.cat((P0[:, None], route, tgt[:, None, :2]), 1)        # opening (or start) .. opening
    # clearance of the route A..Bq against every obstacle and frame
    a, b = route[:, :-1], route[:, 1:]
    half_m = 0.5 * infl
    cx, cr = sst.cyl_xy, sst.cyl_r
    con = sst.cyl_on & (-0.0 < zmax[:, None]) & (sst.cyl_h + infl > zmin[:, None])
    dc = _seg_disc(a[:, :, None], b[:, :, None], cx[:, None]) - cr[:, None]
    ok &= ((dc >= half_m) | ~con[:, None]).all(-1).all(-1)
    bz0, bz1 = sst.box_pos[..., 2] - sst.box_half[..., 2], sst.box_pos[..., 2] + sst.box_half[..., 2]
    bon = sst.box_on & (bz0 - infl < zmax[:, None]) & (bz1 + infl > zmin[:, None])
    db = _seg_to_rect(a[:, :, None], b[:, :, None], sst.box_pos[:, None, :, :2], sst.box_half[:, None, :, :2], sst.box_yaw[:, None])
    ok &= ((db >= half_m) | ~bon[:, None]).all(-1).all(-1)
    df = _seg_to_rect(a[:, :, None], b[:, :, None], gpos[:, None, :, :2], fh[:, None], gyaw[:, None])
    ok &= ((df >= half_m) | ~present[:, None]).all(-1).all(-1)
    lo = torch.tensor(cfg.bounds_lo[:2], device=dev)
    hi = torch.tensor(cfg.bounds_hi[:2], device=dev)
    ok &= ((route >= lo + 1.0) & (route <= hi - 1.0)).all(-1).all(-1)
    # miss rules of the target gate, on everything flown while it is next: out of the previous opening to the entry point
    exempt = has_prev & (sub(st.mate)[ar, legs] == pk)
    seq = torch.cat((P0[:, None], route), 1)
    loc = _rot(seq - tgt[:, None, :2], tyaw[:, None])
    x0, x1 = loc[:, :-1, 0], loc[:, 1:, 0]
    t = (-x0 / torch.where(x1 == x0, 1.0, x1 - x0)).clamp(0, 1)
    yc = loc[:, :-1, 1] + t * (loc[:, 1:, 1] - loc[:, :-1, 1])
    fwd = (x0 < 0) & (x1 >= 0) & (yc.abs() < cfg.miss_lateral)
    behind = (loc[..., 0] > cfg.miss_overshoot - 0.5).any(1)
    ok &= exempt | ~(fwd.any(1) | behind)
    return ok, full


def _check_others(st, cfg, cur_path, legs_checked, new_cols):
    """(N,) True where every leg not in legs_checked keeps 0.5 m (plan) from the frames in new_cols (N,K) (-1: none)."""
    outer = cfg.gate_half + cfg.gate_border
    N, G = st.gate_yaw.shape
    valid = new_cols >= 0
    c = new_cols.clamp(min=0)
    fp = st.gate_pos.gather(1, c[..., None].expand(-1, -1, 3))[..., :2]
    fy = st.gate_yaw.gather(1, c)
    fh = torch.tensor([cfg.gate_depth / 2, outer], device=fp.device)
    a, b = cur_path[:, :, :-1], cur_path[:, :, 1:]                                 # (N,G,K-1,2)
    d = _seg_to_rect(a[:, :, :, None], b[:, :, :, None], fp[:, None, None], fh, fy[:, None, None])   # (N,G,K-1,F)
    used = torch.arange(G, device=fp.device)[None] < st.n_gates[:, None]
    bad = ((d < 0.5) & valid[:, None, None]).any(-1).any(-1) & used & ~legs_checked
    return ~bad.any(1)


def _validate(st, cfg, cols, legs, cur_path, sel=None):
    """Candidate check (module docstring 1-4) for courses whose new companions are columns cols (N,2) and whose legs (N,4)
    (-1: none) need routes. Returns ok (N,), and routes (N,4,KR,2). sel (N,): only these courses are candidates (the
    others come back not ok, and no routes are searched for them, which is most of the cost)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_pos.device
    outer = cfg.gate_half + cfg.gate_border
    r = cfg.drone_radius
    ok = torch.ones(N, dtype=torch.bool, device=dev) if sel is None else sel.clone()
    gpos, gyaw, present = frames(st, cfg)
    real = torch.arange(G, device=dev)[None] < st.n_gates[:, None]
    # 2: tubes against foreign frames, frames apart
    tube_h = torch.tensor([cfg.gate_clear, cfg.gate_half + r], device=dev)
    frame_h = torch.tensor([cfg.gate_depth / 2, outer], device=dev)
    ov = _rects_overlap(gpos[:, :, None, :2], tube_h, gyaw[:, :, None], gpos[:, None, :, :2], frame_h, gyaw[:, None])  # (N,G,G)
    zt = (gpos[:, :, None, 2] - cfg.gate_half - r < gpos[:, None, :, 2] + outer) & (gpos[:, :, None, 2] + cfg.gate_half + r > gpos[:, None, :, 2] - outer)
    eye = torch.eye(G, dtype=torch.bool, device=dev)[None]
    ok &= ~(ov & zt & real[:, :, None] & present[:, None] & ~eye).flatten(1).any(1)
    near = _rects_overlap(gpos[:, :, None, :2], frame_h + 0.5, gyaw[:, :, None], gpos[:, None, :, :2], frame_h + 0.5, gyaw[:, None])
    zf = (gpos[:, :, None, 2] - outer < gpos[:, None, :, 2] + outer + 1.0) & (gpos[:, :, None, 2] + outer + 1.0 > gpos[:, None, :, 2] - outer)
    mates = st.mate[:, :, None] == torch.arange(G, device=dev)[None, None]
    ok &= ~(near & zf & present[:, :, None] & present[:, None] & ~eye & ~mates).flatten(1).any(1)
    # 3: routes of the legs touched
    lv = (legs >= 0) & (legs < st.n_gates[:, None]) & ok[:, None]
    routes = torch.zeros(N, legs.shape[1], KR + 2, 2, device=dev)
    if bool(lv.any()):
        rows = torch.arange(N, device=dev)[:, None].expand_as(legs)[lv]
        lok, lp = leg_routes(st, cfg, rows, legs[lv])
        bad = torch.zeros_like(lv)
        bad[lv] = ~lok
        ok &= ~bad.any(1)
        routes[lv] = lp
    # 4: the other legs keep clear of the new frames
    chk = torch.zeros(N, G, dtype=torch.bool, device=dev)
    chk.scatter_(1, legs.clamp(min=0), legs >= 0)
    ok &= _check_others(st, cfg, cur_path, chk, cols)
    return ok, routes


def _merge(st, new, m):
    mm = lambda x: m.view(-1, *[1] * (x.dim() - 1))
    return type(st)(**{k: torch.where(mm(v), getattr(new, k), v) for k, v in vars(st).items()})


def add(st: TrackState, cfg, gen, base_ref=None):
    """Add pairs and decoys to the courses of st (its last decoy_max columns are free for decoys when decoy_p > 0).
    Returns (state, legs (N,G) whose route was made here, routes (N,G,KR+2,2), info)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_pos.device
    rand = lambda *s: torch.rand(N, *s, generator=gen, device=dev)
    D = cfg.decoy_max if cfg.decoy_p > 0 else 0
    n = st.n_gates
    ar = torch.arange(N, device=dev)
    eligible = torch.ones(N, dtype=torch.bool, device=dev)
    if isinstance(st, MovingTrackState):
        eligible = ~((st.cyl_mv[..., :2].abs().sum(-1) > 0) & st.cyl_on).any(1) & ~((st.box_mv[..., :2].abs().sum(-1) > 0) & st.box_on).any(1)
    from .track import dive_legs, loop_legs, pl3_legs
    eligible = eligible & ~(pl3_legs(st).any(1) | loop_legs(st).any(1) | dive_legs(st).any(1))     # not on courses with a loop, three-gate loop, split-S or dive
    u = rand(4)
    n_pairs = torch.where((u[:, 0] < cfg.pair_p) & eligible, 1 + (u[:, 1] * cfg.pair_max).long().clamp(max=cfg.pair_max - 1), 0)
    n_dec = torch.where((u[:, 2] < cfg.decoy_p) & eligible, 1 + (u[:, 3] * max(D, 1)).long().clamp(max=max(D - 1, 0)), 0) if D else torch.zeros_like(n)
    cur = _fit_all(base_ref) if base_ref is not None else _straight(st)
    cur = cur[:, :, -KR:] if cur.shape[2] >= KR else torch.cat((cur[:, :, :1].expand(-1, -1, KR - cur.shape[2], -1), cur), 2)
    made = torch.zeros(N, G, dtype=torch.bool, device=dev)
    routes = torch.cat((cur[:, :, :1], cur, cur[:, :, -1:]), 2)                       # (N,G,KR+2,2)
    info = dict(pairs=torch.zeros(N, dtype=torch.long, device=dev), next_pairs=torch.zeros(N, dtype=torch.long, device=dev),
                decoys=torch.zeros(N, dtype=torch.long, device=dev), stacked=0, flipped=0, tried=0, failed=0)
    col = torch.arange(G, device=dev)[None]

    def accept(st, cand, okc, legs, rts, cols):
        nonlocal routes, made, cur
        st = _merge(st, cand, okc)
        lv = (legs >= 0) & okc[:, None]
        for q in range(legs.shape[1]):
            m = lv[:, q]
            idx = legs[:, q].clamp(min=0)
            routes[ar, idx] = torch.where(m[:, None, None], rts[:, q], routes[ar, idx])
            cur[ar, idx] = torch.where(m[:, None, None], _fit(rts[:, q]), cur[ar, idx])
            made[ar, idx] |= m
        return st

    # ---- crossover pairs
    for p in range(cfg.pair_max):
        want = n_pairs > p
        done = torch.zeros_like(want)
        lo_i = cfg.pair_from
        nxt = (rand() < cfg.pair_next) | (n - 1 < lo_i + 2)                # drawn once per pair, so failed tries keep the mix
        for _ in range(cfg.comp_tries):                                    # (too few gates for a later partner: the next one)
            sel = want & ~done
            v = rand(3)
            hi_i = torch.where(nxt, n - 2, n - 3)                          # earlier gate i in lo_i .. hi_i
            i = (lo_i + (v[:, 0] * (hi_i - lo_i + 1).clamp(min=0).float()).long()).clamp(max=G - 1)
            span = (n - 1 - (i + 2) + 1).clamp(min=1)                      # later gate j in i + 2 .. n - 1
            j = torch.where(nxt, i + 1, i + 2 + (v[:, 2] * span.float()).long())
            j = j.clamp(max=G - 1)
            sel = sel & (i + 1 <= n - 1) & (j <= n - 1) & (i >= lo_i)
            sel = sel & (st.mate.gather(1, i[:, None])[:, 0] < 0) & (st.mate.gather(1, j[:, None])[:, 0] < 0)
            pos, yaw, okp, stack, flip = _place(st, cfg, i, sel, rand)
            sel = sel & okp
            if not bool(sel.any()):
                continue
            jm, im = col == j[:, None], col == i[:, None]
            gate_pos = torch.where(jm[..., None], pos[:, None], st.gate_pos)
            gate_yaw = torch.where(jm, yaw[:, None], st.gate_yaw)
            mate = torch.where(jm, i[:, None], torch.where(im, j[:, None], st.mate))
            cand = _with(st, gate_pos=gate_pos, gate_yaw=gate_yaw, mate=mate)
            con, bon = _clear_obstacles(cand, cfg, torch.stack((i, j), 1))
            cand = _with(cand, cyl_on=con, box_on=bon)
            legs = torch.stack((i, i + 1, j, j + 1), 1)
            legs = torch.where(legs < n[:, None], legs, -1)
            legs[:, 1] = torch.where(legs[:, 1] == legs[:, 2], -1, legs[:, 1])     # j = i + 1: leg i + 1 listed once
            okc, rts = _validate(cand, cfg, torch.stack((j, torch.full_like(j, -1)), 1), legs, cur, sel)
            okc &= sel
            info["tried"] += int(sel.sum())
            info["failed"] += int((sel & ~okc).sum())
            st = accept(st, cand, okc, legs, rts, None)
            info["pairs"] += okc.long()
            info["next_pairs"] += (okc & (j == i + 1)).long()
            info["stacked"] += int((okc & stack).sum())
            info["flipped"] += int((okc & flip).sum())
            done |= okc
    # ---- decoys, in the last D columns
    for q in range(D):
        c = G - D + q
        want = n_dec > q
        done = torch.zeros_like(want)
        for _ in range(cfg.comp_tries):
            sel = want & ~done
            v = rand(4)
            k = (cfg.decoy_from + (v[:, 0] * (n - cfg.decoy_from).clamp(min=1).float()).long()).clamp(max=G - D - 1)
            sel = sel & (k < n) & (st.mate.gather(1, k[:, None])[:, 0] < 0)
            pos, yaw, okp, stack, flip = _place(st, cfg, k, sel, rand)
            sel = sel & okp
            # the number: plausible (k + 2 or k, 1-based: the gate after or before) or random wrong, never k + 1 (its own)
            plaus = v[:, 1] < cfg.decoy_plausible
            pl = torch.where((v[:, 2] < 0.5) | (k == 0), k + 2, k)
            rnd = 1 + (v[:, 3] * (n + 1).float()).long()                         # 1 .. n + 1, then skip k + 1
            rnd = torch.where(rnd >= k + 1, rnd + 1, rnd)
            num = torch.where(plaus, pl, rnd).float()
            if not bool(sel.any()):
                continue
            cm, km = col == c, col == k[:, None]
            cand = _with(st, gate_pos=torch.where(cm[..., None], pos[:, None], st.gate_pos),
                         gate_yaw=torch.where(cm, yaw[:, None], st.gate_yaw),
                         mate=torch.where(cm, k[:, None], torch.where(km, torch.full_like(st.mate, c), st.mate)),
                         decoy_num=torch.where(cm, num[:, None], st.decoy_num),
                         gate_last=torch.where(cm, 0.0, st.gate_last))
            con, bon = _clear_obstacles(cand, cfg, torch.stack((k, torch.full_like(k, c)), 1))
            cand = _with(cand, cyl_on=con, box_on=bon)
            legs = torch.stack((k, k + 1), 1)
            legs = torch.where(legs < n[:, None], legs, -1)
            okc, rts = _validate(cand, cfg, torch.stack((torch.full_like(k, c), torch.full_like(k, -1)), 1), legs, cur, sel)
            okc &= sel
            info["tried"] += int(sel.sum())
            info["failed"] += int((sel & ~okc).sum())
            st = accept(st, cand, okc, legs, rts, None)
            info["decoys"] += okc.long()
            info["stacked"] += int((okc & stack).sum())
            info["flipped"] += int((okc & flip).sum())
            done |= okc
    return st, made, routes, info


def _fit_all(path):
    """(N,G,K,2) -> (N,G,KR,2)."""
    N, G, K, _ = path.shape
    return _fit(path.reshape(N * G, K, 2)).view(N, G, KR, 2)
