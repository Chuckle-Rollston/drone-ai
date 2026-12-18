"""Obstacle-aware reference path: the shortest route in plan view from the start through every gate in order, around the
obstacles inflated by the drone radius plus a margin.

Method. Every obstacle becomes a convex polygon that contains it, inflated: a cylinder a regular V-gon circumscribed about
the disc of radius r_cyl + inflate, a box its rectangle grown by `inflate` with rounded corners (also circumscribed). Each
gate is a "portal": `portal` points spread evenly across its opening, `gate_half - drone_radius - portal_margin` either
side of the centre (portal=1: the centre only). On every leg the shortest paths from each portal point of the gate before
(or the start) to each portal point of the next gate are found on the visibility graph of those points and the polygon
corners (exact for polygons: a shortest path among polygons bends only at their corners), and a dynamic programme over the
legs picks the best chain of portal points. The polygons are slightly bigger than the inflated shapes, so the path never
cuts into them and its length is at most about (1/cos(pi/V) - 1) of the wrapped arcs too long.

Simplifications, all on the safe side or small:
- Plan view. An obstacle counts on a leg only where its height range (grown by `inflate`) overlaps the heights of the
  leg's two ends; climbing and diving are not counted in the length.
- Leg k sees the obstacles of legs k-1, k and k+1 (`reach` = 1) or only its own (`reach` = 0). Track places obstacles
  well clear of other legs, so farther ones do not matter in practice.
- Gate frames and arena walls are not obstacles; the opening limits are what the portal points stand for.

Everything is batched over courses (and legs) in torch; `shortest` works in chunks to bound memory. This is not a
per-step function: it runs when layouts are made (Track.sample with ref_path) and in evaluation scripts.
"""
from __future__ import annotations

import math

import torch


def _poly_disc(c, rho, V):
    """(..., V, 2) CCW regular V-gon circumscribed about discs of centre c (..., 2) and radius rho (...)."""
    th = torch.arange(V, device=c.device, dtype=c.dtype) * (2 * math.pi / V)
    R = (rho / math.cos(math.pi / V))[..., None]
    return c[..., None, :] + R[..., None] * torch.stack((th.cos(), th.sin()), -1)


def _poly_box(c, half, yaw, infl, V):
    """(..., V, 2) CCW polygon containing the box (centre c, half extents half (...,2), yaw) grown by infl: V/4 points on
    each rounded corner, on a circle of radius infl / cos(pi/V) about it (circumscribed, like _poly_disc)."""
    q = V // 4
    corners = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], device=c.device, dtype=c.dtype)
    # corner j owns angles from 90 j to 90 (j+1) degrees, sampled at the q points that make a circumscribed fan
    th = (torch.arange(4, device=c.device, dtype=c.dtype)[:, None] * (math.pi / 2)
          + (torch.arange(q, device=c.device, dtype=c.dtype)[None] + 0.5) * (math.pi / 2 / q))      # (4,q)
    rr = infl / math.cos(math.pi / (4 * q)) if q > 1 else infl * math.sqrt(2)
    loc = corners[:, None] * half[..., None, None, :] + rr * torch.stack((th.cos(), th.sin()), -1)  # (...,4,q,2)
    loc = loc.flatten(-3, -2)
    cy, sy = yaw.cos()[..., None], yaw.sin()[..., None]
    return c[..., None, :] + torch.stack((loc[..., 0] * cy - loc[..., 1] * sy, loc[..., 0] * sy + loc[..., 1] * cy), -1)


def obstacle_polygons(st, inflate, V=16):
    """Polygons of all obstacle slots of a TrackState in leg order (box k, cylinder 2k, cylinder 2k+1 for leg k):
    poly (N,3G,V,2), on (N,3G), zlo, zhi (N,3G) height range."""
    G = st.gate_yaw.shape[1]
    cyl = _poly_disc(st.cyl_xy, st.cyl_r + inflate, V)                                 # (N,2G,V,2)
    box = _poly_box(st.box_pos[..., :2], st.box_half[..., :2], st.box_yaw, inflate, V)  # (N,G,V,2)
    poly = torch.stack((box, cyl[:, 0::2], cyl[:, 1::2]), 2).flatten(1, 2)
    on = torch.stack((st.box_on, st.cyl_on[:, 0::2], st.cyl_on[:, 1::2]), 2).flatten(1)
    zc = torch.zeros_like(st.cyl_h)
    zlo = torch.stack((st.box_pos[..., 2] - st.box_half[..., 2], zc[:, 0::2], zc[:, 1::2]), 2).flatten(1)
    zhi = torch.stack((st.box_pos[..., 2] + st.box_half[..., 2], st.cyl_h[:, 0::2], st.cyl_h[:, 1::2]), 2).flatten(1)
    assert poly.shape[1] == 3 * G
    return poly, on, zlo, zhi


def _blocked(a, b, poly, pon, tol=1e-4):
    """Does segment a->b pass through the interior of any polygon? a (B,M,2), b (B,M,2) broadcast against each other as
    (B,M,1,2) and (B,1,M,2); poly (B,O,V,2) CCW convex, pon (B,O). Returns (B,M,M). Running along an edge or touching a
    corner is allowed (tol metres)."""
    e0 = poly
    e1 = poly.roll(-1, dims=2)
    d = e1 - e0
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)                              # outward, unit
    A = a[:, :, None, None, None]                                                       # (B,M,1,1,1,2)
    Bp = b[:, None, :, None, None]                                                      # (B,1,M,1,1,2)
    nn, pe = n[:, None, None], e0[:, None, None]                                        # (B,1,1,O,V,2)
    c0 = ((A - pe) * nn).sum(-1)                                                        # (B,M,1,O,V)
    c1 = ((Bp - A) * nn).sum(-1)                                                        # (B,M,M,O,V)
    # inside where c0 + t c1 < -tol for every edge
    lim = (-tol - c0) / torch.where(c1 == 0, torch.ones_like(c1), c1)
    big = torch.full_like(lim, 2.0)
    upper = torch.where(c1 > 0, lim, big).amin(-1).clamp(max=1.0)
    lower = torch.where(c1 < 0, lim, -big).amax(-1).clamp(min=0.0)
    never = ((c1 == 0) & (c0 >= -tol)).any(-1)
    hit = (upper - lower > 1e-6) & ~never & pon[:, None, None]
    return hit.any(-1)


def _inside(p, poly, pon, tol=1e-4):
    """Points p (B,M,2) strictly inside any polygon (B,O,V,2): (B,M)."""
    d = poly.roll(-1, dims=2) - poly
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    f = ((p[:, :, None, None] - poly[:, None]) * n[:, None]).sum(-1)                   # (B,M,O,V)
    return ((f < -tol).all(-1) & pon[:, None]).any(-1)


def shortest(src, dst, poly, pon, max_iter=None):
    """Shortest paths in the plane among convex polygons, for a batch of independent problems.
    src (B,P,2), dst (B,Q,2), poly (B,O,V,2), pon (B,O).
    Returns cost (B,P,Q) (inf where unreachable), and paths (B,P,Q,K,2): the vertices from src to dst, padded at the front
    by repeating the source point."""
    B, P, _ = src.shape
    Q = dst.shape[1]
    O, V = poly.shape[1], poly.shape[2]
    X = torch.cat((src, poly.flatten(1, 2), dst), 1)                                    # (B,M,2)
    M = X.shape[1]
    valid = torch.ones(B, M, dtype=torch.bool, device=X.device)
    corner = torch.zeros(M, dtype=torch.bool, device=X.device)
    corner[P:P + O * V] = True
    own = torch.full((M,), -1, dtype=torch.long, device=X.device)
    own[P:P + O * V] = torch.arange(O, device=X.device).repeat_interleave(V)
    # a corner is usable if its polygon is on and it lies inside no other polygon
    pin = _inside(X, poly, pon)                                                        # inside some polygon...
    # ...other than its own: test again with the own polygon switched off, per polygon (O is small)
    for o in range(O):
        m = own == o
        if m.any():
            pon_o = pon.clone()
            pon_o[:, o] = False
            pin[:, m] = _inside(X[:, m], poly, pon_o)
    valid &= ~pin
    valid[:, corner] &= pon[:, own[corner]]
    vis = ~_blocked(X, X, poly, pon)
    vis &= valid[:, :, None] & valid[:, None, :]
    W = torch.where(vis, (X[:, :, None] - X[:, None]).norm(dim=-1), torch.full((B, M, M), math.inf, device=X.device))
    W[:, :, :P] = math.inf                                                              # sources are only left
    W[:, P + O * V:] = math.inf                                                         # targets are only reached
    d = torch.full((B, P, M), math.inf, device=X.device)
    ar = torch.arange(P, device=X.device)
    d[:, ar, ar] = 0.0
    pred = ar.view(1, P, 1).expand(B, P, M).clone()
    for i in range(max_iter or M):
        cand = d[..., :, None] + W[:, None]                                             # (B,P,M,M): via k to j
        best, arg = cand.min(2)
        better = best < d - 1e-9
        if i % 4 == 3 and not bool(better.any()):
            break
        d = torch.where(better, best, d)
        pred = torch.where(better, arg, pred)
    cost = d[..., P + O * V:]                                                           # (B,P,Q)
    # backtrack from every target; a source is its own predecessor, so the path is padded with it at the front
    node = (P + O * V + torch.arange(Q, device=X.device)).view(1, 1, Q).expand(B, P, Q)
    seq = [node]
    predq = pred[:, :, None].expand(B, P, Q, M)
    for _ in range(M - 1):
        node = predq.gather(3, node[..., None])[..., 0]
        seq.append(node)
    seq = torch.stack(seq[::-1], -1)                                                    # (B,P,Q,M) source first
    # drop leading columns that are padding everywhere
    first_real = (seq != seq[..., :1]).float().argmax(-1)                               # index of the first non-source node
    keep = int((M - first_real[torch.isfinite(cost)].min()).item()) + 1 if bool(torch.isfinite(cost).any()) else 2
    seq = seq[..., M - keep:]
    pts = X[:, None, None].expand(B, P, Q, M, 2).gather(3, seq[..., None].expand(*seq.shape, 2))
    return cost, pts


def portal_points(st, n_points, drone_radius=0.17, gate_half=0.76, margin=0.05):
    """(N,G,P,2) points spread across each gate opening in plan view."""
    w = gate_half - drone_radius - margin
    s = torch.linspace(-1, 1, n_points, device=st.gate_pos.device) if n_points > 1 else torch.zeros(1, device=st.gate_pos.device)
    lat = torch.stack((-st.gate_yaw.sin(), st.gate_yaw.cos()), -1)                     # (N,G,2)
    return st.gate_pos[:, :, None, :2] + (w * s)[None, None, :, None] * lat[:, :, None]


def reference(st, inflate=0.27, V=16, portal=1, reach=0, drone_radius=0.17, gate_half=0.76, budget=6e7):
    """Shortest route of every course in a TrackState. Returns dict(length (N,), leg_length (N,G), path (N,G,K,2):
    per leg the polyline from where the route leaves the previous gate (or the start) to where it crosses the next gate,
    padded at the front with its first point; unused legs repeat the last gate). Unreachable legs (should not happen with
    Track layouts) are replaced by the straight line, and counted in 'blocked' (N,)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_pos.device
    poly, on, zlo, zhi = obstacle_polygons(st, inflate, V)                              # (N,3G,V,2)
    used = torch.arange(G, device=dev)[None] < st.n_gates[:, None]
    portals = portal_points(st, portal, drone_radius, gate_half)                        # (N,G,P,2)
    P = portals.shape[2]
    srcs = torch.cat((st.start_pos[:, None, None, :2].expand(N, 1, P, 2), portals[:, :-1]), 1)    # (N,G,P,2)
    z = st.gate_pos[..., 2]
    za = torch.cat((st.start_pos[:, None, 2], z[:, :-1]), 1)
    zmin, zmax = torch.minimum(za, z), torch.maximum(za, z)
    # obstacle slots each leg sees
    offs = torch.arange(-reach, reach + 1, device=dev)
    legs = (torch.arange(G, device=dev)[:, None] + offs[None]).clamp(0, G - 1)          # (G,R)
    slot = (3 * legs[..., None] + torch.arange(3, device=dev)).flatten(1)               # (G,3R)
    dup = torch.zeros_like(slot, dtype=torch.bool)                                      # clamping repeats legs at the ends
    for j in range(1, slot.shape[1]):
        dup[:, j] = (slot[:, :j] == slot[:, j:j + 1]).any(1)
    lp = poly[:, slot]                                                                  # (N,G,S,V,2)
    lon = on[:, slot] & ~dup[None] & used[..., None]
    lon &= (zlo[:, slot] - inflate < zmax[..., None]) & (zhi[:, slot] + inflate > zmin[..., None])
    flat = lambda x: x.flatten(0, 1)
    S_, D_, PL, PO = flat(srcs), flat(portals), flat(lp), flat(lon)
    m = flat(used)
    idx = torch.where(m)[0]
    cost = torch.full((N * G, P, P), math.inf, device=dev)
    paths = []
    M = 2 * P + PL.shape[1] * V
    chunk = max(1, int(budget / (M * M * PL.shape[1] * V)))
    for c in idx.split(chunk):
        cc, pp = shortest(S_[c], D_[c], PL[c], PO[c])
        cost[c] = cc
        paths.append((c, pp))
    K = max(pp.shape[3] for _, pp in paths)
    pts = D_[:, None, :, None].expand(N * G, P, P, K, 2).clone()                        # unused legs: the gate itself
    for c, pp in paths:
        pad = K - pp.shape[3]
        pts[c] = torch.cat((pp[..., :1, :].expand(*pp.shape[:3], pad, 2), pp), 3) if pad else pp
    straight = (D_[:, None] - S_[:, :, None]).norm(dim=-1)                              # (NG,P,P)
    blocked_leg = ~torch.isfinite(cost) & m[:, None, None]
    lin = torch.linspace(0, 1, K, device=dev)
    line = S_[:, :, None, None] + lin[:, None] * (D_[:, None, :, None] - S_[:, :, None, None])
    pts = torch.where(blocked_leg[..., None, None], line, pts)
    cost = torch.where(blocked_leg, straight, cost)
    cost = torch.where(m[:, None, None], cost, torch.zeros_like(cost)).view(N, G, P, P)
    pts = pts.view(N, G, P, P, K, 2)
    # dynamic programme over legs: D[k][q] = best length to portal point q of gate k
    Dk = cost[:, 0, 0]                                                                  # leg 0 leaves the start (all rows equal)
    choice = [torch.zeros(N, P, dtype=torch.long, device=dev)]
    for k in range(1, G):
        tot = Dk[:, :, None] + cost[:, k]                                               # (N,P from,P to)
        best, arg = tot.min(1)
        Dk = torch.where(used[:, k, None], best, Dk)
        choice.append(torch.where(used[:, k, None], arg, torch.arange(P, device=dev).expand(N, P)))
    last = st.n_gates - 1
    q = Dk.argmin(1)
    length = Dk.gather(1, q[:, None])[:, 0]
    # backtrack the chosen portal points
    to = [None] * G
    cur = q
    for k in range(G - 1, -1, -1):
        to[k] = cur
        cur = choice[k].gather(1, cur[:, None])[:, 0]
    to = torch.stack(to, 1)                                                             # (N,G) portal point reached at gate k
    fr = torch.cat((torch.zeros(N, 1, dtype=torch.long, device=dev), to[:, :-1]), 1)
    ar, gr = torch.arange(N, device=dev)[:, None], torch.arange(G, device=dev)[None]
    path = pts[ar, gr, fr, to]                                                          # (N,G,K,2)
    leg_len = cost[ar, gr, fr, to]
    # legs after the last gate: repeat the last gate's crossing point
    endp = path[torch.arange(N, device=dev), last, -1]
    path = torch.where(used[..., None, None], path, endp[:, None, None])
    leg_len = torch.where(used, leg_len, torch.zeros_like(leg_len))
    nblk = (blocked_leg.view(N, G, P, P)[ar, gr, fr, to]).sum(1)
    return dict(length=leg_len.sum(1), leg_length=leg_len, path=path, blocked=nblk, dp_length=length)


def polyline_dist(p, path):
    """Distance in plan view from points p (N,2) to polylines path (N,K,2). Zero-length segments are fine."""
    a, b = path[:, :-1], path[:, 1:]
    d = b - a
    t = (((p[:, None] - a) * d).sum(-1) / d.square().sum(-1).clamp(min=1e-12)).clamp(0, 1)
    return (p[:, None] - (a + t[..., None] * d)).norm(dim=-1).amin(1)


def flown_length(pos, live, gates_passed, n_gates):
    """Plan-view length flown from the start until the last gate is passed. pos (T,N,3), live (T,N), gates_passed (T,N)
    from evaluate(record=True). Returns (N,), nan for flights that did not pass every gate."""
    xy = pos[..., :2]
    seg = (xy[1:] - xy[:-1]).norm(dim=-1)                                               # (T-1,N)
    racing = (gates_passed[:-1] < n_gates[None]) & live[:-1]
    L = (seg * racing).sum(0)
    done = (gates_passed >= n_gates[None]).any(0)
    return torch.where(done, L, torch.full_like(L, math.nan))
