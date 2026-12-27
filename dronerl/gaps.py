"""Gaps between obstacles: two cylinders flanking the straight line of a leg, for test courses and for the gap curriculum.

A pair on leg k (the leg that ends at gate k) takes the leg's first two cylinder slots (2k and 2k+1 by default) and switches its
boxes off. Its gap is centred
`shift` metres to the side of the straight line between the leg's ends, `along` of the way along it, and is `width` metres
wide between the two surfaces. Pairs obey the rules of track.py: clear of other legs, of gate frames and corridors and of the
start, and any other obstacle that would come too close to a pair is switched off. Legs where a pair cannot stand legally
keep their own obstacles.
"""
from __future__ import annotations

import math
import random

import torch

from .track import TrackCfg, TrackState

GAP_HEIGHT = 7.0        # m; taller than the arena is useful, so a pair cannot be flown over


def leg_ends(st: TrackState):
    """Start (N,G,2) and end (N,G,2) of every leg in plan view, and whether the leg is used (N,G)."""
    g = st.gate_pos[..., :2]
    a = torch.cat((st.start_pos[:, None, :2], g[:, :-1]), 1)
    used = torch.arange(g.shape[1], device=g.device)[None] < st.n_gates[:, None]
    return a, g, used


def seg_dist(q, a, b):
    """Distance from points q (N,P,2) to segments a-b (N,G,2): (N,P,G)."""
    d = (b - a)[:, None]
    t = (((q[:, :, None] - a[:, None]) * d).sum(-1) / d.square().sum(-1).clamp(min=1e-9)).clamp(0, 1)
    return (q[:, :, None] - (a[:, None] + t[..., None] * d)).norm(dim=-1)


def pair_geometry(st: TrackState, width, radius, along, shift):
    """Centres (N,G,2,2) of the two cylinders of a pair on every leg, the gap centre (N,G,2), leg direction and normal."""
    a, b, _ = leg_ends(st)
    d = b - a
    u = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    nrm = torch.stack((-u[..., 1], u[..., 0]), -1)
    mid = a + along[..., None] * d + shift[..., None] * nrm
    off = (width / 2 + radius)[..., None, None] * torch.tensor([1.0, -1.0], device=d.device)[:, None]
    return mid[..., None, :] + off * nrm[..., None, :], mid, u, nrm


def add_pairs(st: TrackState, cfg: TrackCfg, legs, width, radius, along, shift):
    """Put a pair on every leg where `legs` (N,G) is true and the rules allow it. Returns the new state and where pairs stand."""
    N, G = legs.shape
    dev = legs.device
    from .track import per_leg
    C, B = per_leg(st)
    c, _, _, _ = pair_geometry(st, width, radius, along, shift)          # (N,G,2,2)
    a, b, used = leg_ends(st)
    if C > 2:                                                              # extra slots of a dense leg: copies, never placed
        c = torch.cat((c, c[:, :, :1].expand(-1, -1, C - 2, -1)), 2)
    q = c.flatten(1, 2)                                                    # (N,CG,2): cylinder C k + j of leg k
    r = radius.repeat_interleave(C, 1)
    own = torch.arange(C * G, device=dev) // C
    pair = (torch.arange(C * G, device=dev) % C < 2)[None]
    k = torch.arange(G, device=dev)
    # clear of the other legs
    dleg = seg_dist(q, a, b)                                               # (N,CG,G)
    other = (own[:, None] != k[None]) & used[:, None]
    ok = ((dleg >= r[..., None] + 1.7) | ~other).all(-1)
    # gate frames and corridors (as in Track._sample_chunk)
    frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
    cg, sg = st.gate_yaw.cos(), st.gate_yaw.sin()
    rel = q[:, :, None] - st.gate_pos[:, None, :, :2]
    gx = rel[..., 0] * cg[:, None] + rel[..., 1] * sg[:, None]
    gy = rel[..., 1] * cg[:, None] - rel[..., 0] * sg[:, None]
    over = torch.relu(gx.abs() - cfg.gate_clear)
    good = (over * over + gy * gy >= (r[..., None] + cfg.corridor_half) ** 2) & (gx * gx + gy * gy >= (r[..., None] + frame) ** 2)
    ok &= (good | ~used[:, None]).all(-1)
    ok &= (q - st.start_pos[:, None, :2]).norm(dim=-1) >= r + cfg.start_clear
    # inside the arena with room to spare
    lo, hi = torch.tensor(cfg.bounds_lo[:2], device=dev), torch.tensor(cfg.bounds_hi[:2], device=dev)
    ok &= ((q - r[..., None] >= lo) & (q + r[..., None] <= hi)).all(-1)
    placed = legs & used & ok.view(N, G, C)[..., :2].all(-1)
    p2 = placed.repeat_interleave(C, 1) & pair

    cyl_xy = torch.where(p2[..., None], q, st.cyl_xy)
    cyl_r = torch.where(p2, r, st.cyl_r)
    cyl_h = torch.where(p2, torch.full_like(st.cyl_h, GAP_HEIGHT), st.cyl_h)
    cyl_on = st.cyl_on | p2
    box_on = st.box_on & ~placed.repeat_interleave(B, 1)
    # any other obstacle too close to a pair gives way
    pr = torch.where(p2, r, -1e3)                                          # pair radii, or "absent"
    R_cyl = st.cyl_r
    R_box = st.box_half[..., :2].norm(dim=-1)
    near_c = ((st.cyl_xy[:, :, None] - q[:, None]).norm(dim=-1) < R_cyl[..., None] + pr[:, None] + cfg.min_gap) & p2[:, None]
    near_b = ((st.box_pos[:, :, None, :2] - q[:, None]).norm(dim=-1) < R_box[..., None] + pr[:, None] + cfg.min_gap) & p2[:, None]
    cyl_on = cyl_on & (p2 | ~near_c.any(-1))
    box_on = box_on & ~near_b.any(-1)
    new = TrackState(**vars(st))
    new.cyl_xy, new.cyl_r, new.cyl_h, new.cyl_on, new.box_on = cyl_xy, cyl_r, cyl_h, cyl_on, box_on
    return new, placed


def random_pairs(st: TrackState, cfg: TrackCfg, share: float, gen: torch.Generator):
    """Gap curriculum: in a `share` of the courses, put pairs of 1.2 to 3 m gaps on about half of the legs after the first."""
    N, G = st.gate_yaw.shape
    dev = st.gate_yaw.device
    rand = lambda *s: torch.rand(N, *s, generator=gen, device=dev)
    u = rand(G, 5)
    legs = (rand(1) < share) & (u[..., 0] < 0.5) & (torch.arange(G, device=dev) >= 1)
    width = cfg.min_gap + (3.0 - cfg.min_gap) * u[..., 1]
    return add_pairs(st, cfg, legs, width, 0.15 + 0.25 * u[..., 2], 0.35 + 0.3 * u[..., 3], 0.3 * (2 * u[..., 4] - 1))


# ------------------------------------------------------------------ fixed test courses
GAP_GATES = 6


def gap_course(width: float | None, variant: int = 0) -> tuple[TrackState, dict]:
    """One test course (N=1): 6 gates, legs of 12-16 m with turns of up to 20 deg, a pair on every leg after the first with its
    gap on the straight line, or no obstacles at all when width is None. Returns the state and the pair geometry."""
    from .courses import _Fixed                                             # courses imports track, not us
    rnd = random.Random(1000 + variant)
    n = GAP_GATES
    head = [0.0]
    for _ in range(n - 1):
        head.append(head[-1] + rnd.choice((-1, 1)) * rnd.uniform(8.0, 20.0))
    legs = [8.0] + [rnd.uniform(12.0, 16.0) for _ in range(n - 1)]
    h = torch.deg2rad(torch.tensor(head))
    step = torch.stack((h.cos(), h.sin()), 1) * torch.tensor(legs)[:, None]
    p = torch.cat((torch.zeros(1, 2), step.cumsum(0)))
    p = p - (p.amin(0) + p.amax(0)) / 2
    cfg = TrackCfg(fixed_gates=n, yaw_jitter_deg=(0.0, 0.0))
    z = torch.full((n,), 1.2 + 0.3 * (cfg.gate_z[1] - cfg.gate_z[0]))
    t = torch.linspace(0, 1, 8)[:, None]
    route = dict(p=p[None], head=h[None], z=z[None], pts=(p[:-1, None] + t * step[:, None])[None])
    st = _Fixed(route, cfg, variant).sample(torch.tensor([0.0]))             # difficulty 0: no obstacles
    radius = 0.25 if variant % 2 else 0.4
    geo = dict(width=width, radius=radius, along=0.4 + 0.2 * rnd.random(), legs=list(range(1, n)))
    if width is None:
        return st, geo
    one = lambda v: torch.full((1, n), float(v))
    legs_m = (torch.arange(n) >= 1)[None]
    st, placed = add_pairs(st, cfg, legs_m, one(width), one(radius), one(geo["along"]), one(0.0))
    assert placed[0, 1:].all(), f"pair did not fit on variant {variant}"
    return st, geo


def classify(pos, live, st: TrackState, geo_list, idx):
    """Through or around each pair. pos (T,N,3), live (T,N) from evaluate(record=True); idx (N,) which course each env flew.
    Returns (crossed (N,L), through (N,L), lateral offset at the crossing (N,L)) for the legs listed in geo['legs']."""
    T, N, _ = pos.shape
    L = len(geo_list[0]["legs"])
    out = [torch.zeros(N, L, dtype=torch.bool), torch.zeros(N, L, dtype=torch.bool), torch.full((N, L), math.nan)]
    for v, geo in enumerate(geo_list):
        sel = torch.where(idx == v)[0]
        if not len(sel) or geo["width"] is None and "half" not in geo:
            continue
        a, b, _ = leg_ends(TrackState(**{k: x[v:v + 1].cpu() for k, x in vars(st).items()}))
        legs = torch.tensor(geo["legs"])
        a, b = a[0, legs], b[0, legs]
        d = b - a
        u = d / d.norm(dim=-1, keepdim=True)
        nrm = torch.stack((-u[:, 1], u[:, 0]), -1)
        mid = a + geo["along"] * d
        xy = pos[:, sel, None, :2] - mid                                    # (T,n,L,2)
        s, y = (xy * u).sum(-1), (xy * nrm).sum(-1)
        ok = live[1:, sel, None] & live[:-1, sel, None]
        cross = (s[:-1] < 0) & (s[1:] >= 0) & ok
        first = cross.float().argmax(0)                                     # (n,L)
        got = cross.any(0)
        g = lambda x, i: x.gather(0, i[None]).squeeze(0)
        s0, s1, y0, y1 = g(s[:-1], first), g(s[1:], first), g(y[:-1], first), g(y[1:], first)
        lat = y0 + (y1 - y0) * (-s0 / (s1 - s0).clamp(min=1e-9))
        half = geo["half"] if "half" in geo else geo["width"] / 2 + geo["radius"]   # between the two centres
        out[0][sel], out[1][sel] = got, got & (lat.abs() < half)
        out[2][sel] = torch.where(got, lat, torch.full_like(lat, math.nan))
    return tuple(out)


def gap_eval(policy, width, episodes=2000, variants=8, difficulty=1.0, device="mps", seed=11, params=None, track_kw=None):
    """Fly the test courses of one gap width (None = the same courses without obstacles). Returns evaluate()'s metrics plus
    pairs_reached (pairs whose line the drone crossed), through (share of those passed between the two cylinders) and the
    median lateral offset from the gap centre at the crossing. Without obstacles, 'through' means within a 2 m gap."""
    from .evaluate import evaluate
    built = [gap_course(width, v) for v in range(variants)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    geos = [g for _, g in built]
    if width is None:
        for g in geos:
            g["half"] = 1.0 + g["radius"]
    r, tr, _, _, _ = evaluate(policy, episodes, difficulty, device, seed, course_cfg=TrackCfg(layout=st, **(track_kw or {})), record=True, params=params)
    crossed, through, lat = classify(tr["pos"], tr["live"], st, geos, torch.arange(episodes) % variants)
    n = int(crossed.sum())
    r.update(pairs_reached=n, through=int(through.sum()) / max(n, 1), median_abs_offset=float(lat[crossed].abs().median()) if n else None,
             cylinder_crash=r["fail_reasons"].get(2, 0) / episodes)
    return r, built


def height_drift(pos, live, gates_passed, st: TrackState, idx, gates=(2, 3, 4), before=0.5, tol=0.3):
    """Mean height (m) of the drone above the next gate's centre when it is `before` m (+-tol, along the gate normal in plan view)
    short of that gate's plane, over the listed gates (columns) and all flights that get there. pos (T,N,3), live (T,N),
    gates_passed (T,N) from evaluate(record=True); idx (N,) the course (row of st) each env flew. NaN if no flight gets there.
    21 Dec: camera students drifted high on level courses (top-bar hits); the teachers stay within ~0.1 m."""
    pos, live, gp = pos.cpu(), live.cpu(), gates_passed.cpu().long()
    out = []
    for g in gates:
        c = st.gate_pos[idx, g].cpu()
        y = st.gate_yaw[idx, g].cpu()
        n = torch.stack([y.cos(), y.sin()], 1)
        along = ((pos[..., :2] - c[None, :, :2]) * n[None]).sum(-1)
        m = live & (gp == g) & ((along + before).abs() < tol)
        out.append(torch.where(m, pos[..., 2] - c[None, :, 2], torch.nan))
    return float(torch.stack(out).nanmean())
