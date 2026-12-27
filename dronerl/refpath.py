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

Adaptive margin (`inflate_min` given): each obstacle is grown by its own amount, the full `inflate` where it has room and
less beside a close neighbour, so narrow gaps stay open to the route: m_i = clamp(min_j d_ij / 2 - gap_slack, inflate_min,
inflate), where d_ij is the plan-view distance between the surfaces of obstacles i and j (boxes by their bounding circle, which
only makes d smaller and the margin safer for the gap) over every other active obstacle j of the course. A gap of width d then
keeps a corridor of at least 2 gap_slack between the two grown shapes, as long as d / 2 - gap_slack >= inflate_min.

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


def obstacle_margins(st, inflate, inflate_min, gap_slack=0.05):
    """Per-obstacle margin for the adaptive mode (module docstring): (cyl (N,2G), box (N,G)) in metres."""
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)                                 # (N,M,2)
    r = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    d = (xy[:, :, None] - xy[:, None]).norm(dim=-1) - r[:, :, None] - r[:, None]          # surface distance (N,M,M)
    eye = torch.eye(xy.shape[1], dtype=torch.bool, device=xy.device)
    d = torch.where(on[:, :, None] & on[:, None] & ~eye, d, torch.full_like(d, math.inf))
    m = (d.amin(2) / 2 - gap_slack).clamp(min=inflate_min, max=inflate)
    C = st.cyl_xy.shape[1]
    return m[:, :C], m[:, C:]


def obstacle_polygons(st, inflate, V=16, inflate_min=None):
    """Polygons of all obstacle slots of a TrackState in leg order (per leg its boxes, then its cylinders; track.leg_obstacles):
    poly (N,3G,V,2), on (N,3G), zlo, zhi (N,3G) height range, infl (N,3G) the margin of each slot."""
    G = st.gate_yaw.shape[1]
    if inflate_min is None:
        mc, mb = torch.full_like(st.cyl_r, inflate), torch.full_like(st.box_yaw, inflate)
    else:
        mc, mb = obstacle_margins(st, inflate, inflate_min)
    cyl = _poly_disc(st.cyl_xy, st.cyl_r + mc, V)                                      # (N,2G,V,2)
    box = _poly_box(st.box_pos[..., :2], st.box_half[..., :2], st.box_yaw, mb[..., None, None, None], V)  # (N,G,V,2)
    from .track import leg_obstacles
    N = box.shape[0]
    cat = lambda b, c: torch.cat((b.reshape(N, G, -1, *b.shape[2:]), c.reshape(N, G, -1, *c.shape[2:])), 2).flatten(1, 2)
    poly, infl = cat(box, cyl), cat(mb, mc)
    _, _, on, zlo, zhi, _ = leg_obstacles(st)
    on, zlo, zhi = on.flatten(1), zlo.flatten(1), zhi.flatten(1)
    return poly, on, zlo, zhi, infl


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


_BLOCKED_SRC = """
// One thread per (problem b, segment start i, segment end j): does a[b,i] -> b[b,j] pass through the interior of any active
// polygon? Same arithmetic as refpath._blocked (normals n and corners e0 come from it), without the (B,M,M,O,V) temporaries.
kernel void blocked(device bool* out [[buffer(0)]], constant float2* a [[buffer(1)]], constant float2* bp [[buffer(2)]],
                    constant float2* e0 [[buffer(3)]], constant float2* nrm [[buffer(4)]], constant bool* pon [[buffer(5)]],
                    constant int* dims [[buffer(6)]], uint t [[thread_position_in_grid]]) {
    const int M = dims[0], O = dims[1], V = dims[2], total = dims[3];
    if ((int)t >= total) return;
    const int j = t % M, i = (t / M) % M, b = t / (M * M);
    const float2 A = a[b * M + i], B = bp[b * M + j];
    const float tol = 1e-4f;
    bool hit = false;
    for (int o = 0; o < O && !hit; ++o) {
        if (!pon[b * O + o]) continue;
        float upper = 2.0f, lower = -2.0f;
        bool never = false;
        const int base = (b * O + o) * V;
        for (int v = 0; v < V; ++v) {
            const float2 n = nrm[base + v], pe = e0[base + v];
            const float c0 = (A.x - pe.x) * n.x + (A.y - pe.y) * n.y;
            const float c1 = (B.x - A.x) * n.x + (B.y - A.y) * n.y;
            const float lim = (-tol - c0) / (c1 == 0.0f ? 1.0f : c1);
            if (c1 > 0.0f) upper = min(upper, lim);
            if (c1 < 0.0f) lower = max(lower, lim);
            never = never || (c1 == 0.0f && c0 >= -tol);
        }
        upper = min(upper, 1.0f);
        lower = max(lower, 0.0f);
        hit = (upper - lower > 1e-6f) && !never;
    }
    out[t] = hit;
}
"""


def _blocked_metal(a, b, poly, pon, tol=1e-4):
    """_blocked as one Metal kernel (metal.py): same rule and arithmetic, far less memory traffic. a and b (B,M,2)."""
    from .metal import library
    assert tol == 1e-4 and a.shape == b.shape
    e0 = poly
    d = e0.roll(-1, dims=2) - e0
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    B, M, _ = a.shape
    O, V = poly.shape[1], poly.shape[2]
    out = torch.empty(B, M, M, dtype=torch.bool, device=a.device)
    dims = torch.tensor([M, O, V, B * M * M], dtype=torch.int32, device=a.device)
    library("refpath_blocked", _BLOCKED_SRC).blocked(out, a.contiguous(), b.contiguous(), e0.contiguous(), n.contiguous(),
                                                     pon.contiguous(), dims, threads=B * M * M)
    return out


_RELAX_SRC = """
// Bellman-Ford relaxation of shortest(), one 128-thread group per (problem b, source p), the same Jacobi iteration as the
// PyTorch loop: every step, for each node j, best = min over k (first k on ties, as min()) of d[k] + W[b, k, j], and d[j],
// pred[j] take it where best < d[j] - 1e-9. Stops after the first step that changes nothing (later steps change nothing).
kernel void relax(device float* dout [[buffer(0)]], device long* pout [[buffer(1)]], constant float* W [[buffer(2)]],
                  constant int* dims [[buffer(3)]], uint gid [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    const int P = dims[0], max_iter = dims[1];
    const int b = gid / P, p = gid % P;
    threadgroup float d0[M], d1[M];
    threadgroup long pr[M];
    threadgroup atomic_int changed;
    for (int j = tid; j < M; j += 128) { d0[j] = j == p ? 0.0f : INFINITY; pr[j] = p; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* cur = d0;
    threadgroup float* nxt = d1;
    constant float* Wb = W + (long)b * M * M;
    for (int it = 0; it < max_iter; ++it) {
        if (tid == 0) atomic_store_explicit(&changed, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tid; j < M; j += 128) {
            float best = INFINITY;
            int arg = 0;
            for (int k = 0; k < M; ++k) {
                const float c = cur[k] + Wb[k * M + j];
                if (c < best) { best = c; arg = k; }
            }
            const float dj = cur[j];
            if (best < dj - 1e-9f) { nxt[j] = best; pr[j] = arg; atomic_store_explicit(&changed, 1, memory_order_relaxed); }
            else nxt[j] = dj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int any = atomic_load_explicit(&changed, memory_order_relaxed);
        threadgroup float* t = cur; cur = nxt; nxt = t;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!any) break;
    }
    for (int j = tid; j < M; j += 128) { dout[((long)b * P + p) * M + j] = cur[j]; pout[((long)b * P + p) * M + j] = pr[j]; }
}
"""


def _relax_metal(W, P, max_iter):
    """Distances d (B,P,M) and predecessors pred (B,P,M) of shortest()'s relaxation loop, as one Metal kernel."""
    from .metal import library
    B, M, _ = W.shape
    d = torch.empty(B, P, M, device=W.device)
    pred = torch.empty(B, P, M, dtype=torch.long, device=W.device)
    dims = torch.tensor([P, max_iter], dtype=torch.int32, device=W.device)
    library(f"refpath_relax{M}", f"#define M {M}\n" + _RELAX_SRC).relax(d, pred, W.contiguous(), dims, threads=B * P * 128,
                                                                         group_size=128)
    return d, pred


_INSIDE_SRC = """
// out[b, m] = point m strictly inside some switched-on polygon other than its own (own[m], -1 for none): _inside's rule,
// f = (p - corner) . normal < -tol on every edge, with the same arithmetic. One thread per (b, m).
kernel void inside(device bool* out [[buffer(0)]], constant float2* X [[buffer(1)]], constant float2* poly [[buffer(2)]],
                   constant float2* nrm [[buffer(3)]], constant bool* pon [[buffer(4)]], constant long* own [[buffer(5)]],
                   constant int* dims [[buffer(6)]], uint t [[thread_position_in_grid]]) {
    const int M = dims[0], O = dims[1], V = dims[2], total = dims[3];
    if ((int)t >= total) return;
    const int b = t / M, m = t % M;
    const float2 p = X[t];
    bool hit = false;
    for (int o = 0; o < O && !hit; ++o) {
        if (!pon[b * O + o] || o == own[m]) continue;
        bool all_in = true;
        for (int v = 0; v < V && all_in; ++v) {
            const float2 c = poly[(b * O + o) * V + v], n = nrm[(b * O + o) * V + v];
            const float f = (p.x - c.x) * n.x + (p.y - c.y) * n.y;
            all_in = f < -1e-4f;
        }
        hit = all_in;
    }
    out[t] = hit;
}
"""


def _inside_own_metal(X, poly, pon, own):
    """shortest()'s corner test as one kernel: (B,M) points inside a switched-on polygon other than their own."""
    from .metal import library
    d = poly.roll(-1, dims=2) - poly
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    B, M, _ = X.shape
    O, V = poly.shape[1], poly.shape[2]
    out = torch.empty(B, M, dtype=torch.bool, device=X.device)
    dims = torch.tensor([M, O, V, B * M], dtype=torch.int32, device=X.device)
    library("refpath_inside", _INSIDE_SRC).inside(out, X.contiguous(), poly.contiguous(), n.contiguous(), pon.contiguous(),
                                                  own.contiguous(), dims, threads=B * M)
    return out


def _inside(p, poly, pon, tol=1e-4):
    """Points p (B,M,2) strictly inside any polygon (B,O,V,2): (B,M)."""
    d = poly.roll(-1, dims=2) - poly
    n = torch.stack((d[..., 1], -d[..., 0]), -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    f = ((p[:, :, None, None] - poly[:, None]) * n[:, None]).sum(-1)                   # (B,M,O,V)
    return ((f < -tol).all(-1) & pon[:, None]).any(-1)


def shortest(src, dst, poly, pon, max_iter=None, blocked=None, check_every=4):
    """Shortest paths in the plane among convex polygons, for a batch of independent problems.
    src (B,P,2), dst (B,Q,2), poly (B,O,V,2), pon (B,O).
    Returns cost (B,P,Q) (inf where unreachable), and paths (B,P,Q,K,2): the vertices from src to dst, padded at the front
    by repeating the source point. blocked: a replacement for _blocked (same contract). check_every: iterations between
    convergence checks (each is a GPU sync; more iterations past convergence change nothing)."""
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
    from .metal import use_fused
    fused = use_fused(X.device)
    if fused:
        pin = _inside_own_metal(X, poly, pon, own)
    else:
        pin = _inside(X, poly, pon)                                                    # inside some polygon...
        # ...other than its own: test again with the own polygon switched off, per polygon (O is small; slices, no sync)
        for o in range(O):
            sl = slice(P + o * V, P + (o + 1) * V)
            pon_o = pon.clone()
            pon_o[:, o] = False
            pin[:, sl] = _inside(X[:, sl], poly, pon_o)
    valid &= ~pin
    valid[:, P:P + O * V] &= pon.repeat_interleave(V, 1)
    if blocked is None:
        blocked = _blocked_metal if fused else _blocked
    vis = ~blocked(X, X, poly, pon)
    vis &= valid[:, :, None] & valid[:, None, :]
    W = torch.where(vis, (X[:, :, None] - X[:, None]).norm(dim=-1), torch.full((B, M, M), math.inf, device=X.device))
    W[:, :, :P] = math.inf                                                              # sources are only left
    W[:, P + O * V:] = math.inf                                                         # targets are only reached
    if fused:
        d, pred = _relax_metal(W, P, max_iter or M)
    ar = torch.arange(P, device=X.device)
    if not fused:
        d = torch.full((B, P, M), math.inf, device=X.device)
        d[:, ar, ar] = 0.0
        pred = ar.view(1, P, 1).expand(B, P, M).clone()
    for i in range(0 if fused else max_iter or M):
        cand = d[..., :, None] + W[:, None]                                             # (B,P,M,M): via k to j
        best, arg = cand.min(2)
        better = best < d - 1e-9
        if i % check_every == check_every - 1 and not bool(better.any()):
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


def reference(st, inflate=0.27, V=16, portal=1, reach=0, drone_radius=0.17, gate_half=0.76, budget=6e7, inflate_min=None):
    """Shortest route of every course in a TrackState. Returns dict(length (N,), leg_length (N,G), path (N,G,K,2):
    per leg the polyline from where the route leaves the previous gate (or the start) to where it crosses the next gate,
    padded at the front with its first point; unused legs repeat the last gate). Unreachable legs (should not happen with
    Track layouts) are replaced by the straight line, and counted in 'blocked' (N,)."""
    N, G = st.gate_yaw.shape
    dev = st.gate_pos.device
    poly, on, zlo, zhi, infl = obstacle_polygons(st, inflate, V, inflate_min)           # (N,3G,V,2)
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
    L = poly.shape[1] // G                                                              # slots per leg
    slot = (L * legs[..., None] + torch.arange(L, device=dev)).flatten(1)               # (G,LR)
    dup = torch.zeros_like(slot, dtype=torch.bool)                                      # clamping repeats legs at the ends
    for j in range(1, slot.shape[1]):
        dup[:, j] = (slot[:, :j] == slot[:, j:j + 1]).any(1)
    lp = poly[:, slot]                                                                  # (N,G,S,V,2)
    lon = on[:, slot] & ~dup[None] & used[..., None]
    lon &= (zlo[:, slot] - infl[:, slot] < zmax[..., None]) & (zhi[:, slot] + infl[:, slot] > zmin[..., None])
    flat = lambda x: x.flatten(0, 1)
    S_, D_, PL, PO = flat(srcs), flat(portals), flat(lp), flat(lon)
    m = flat(used)
    idx = torch.where(m)[0]
    cost = torch.full((N * G, P, P), math.inf, device=dev)
    paths = []
    M = 2 * P + PL.shape[1] * V
    from .metal import use_fused
    if use_fused(dev):          # the Metal visibility test has no (B,M,M,O,V) temporaries: bound the (B,P,M,M) relaxation instead
        chunk = max(1, int(budget / (M * M * P)))
    else:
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


# ------------------------------------------------------------------ live replanning (moving obstacles)
def _seg_disc(a, b, c):
    """Plan-view distance from segments a-b (...,2) to points c (...,2), broadcast."""
    d = b - a
    t = (((c - a) * d).sum(-1) / d.square().sum(-1).clamp(min=1e-12)).clamp(0, 1)
    return (c - (a + t[..., None] * d)).norm(dim=-1)


def _seg_rect(a, b, h):
    """Distance from segments a-b (...,2) to the axis-aligned rectangles |x| <= h_x, |y| <= h_y (h (...,2)), all in the
    rectangle's frame and broadcast; 0 where the segment touches or crosses the rectangle."""
    d = b - a
    big = torch.full_like(d, 1e9)
    nz = d.abs() > 1e-9
    inv = torch.where(nz, 1 / torch.where(nz, d, torch.ones_like(d)), big)
    t1, t2 = (-h - a) * inv, (h - a) * inv
    lo = torch.where(nz, torch.minimum(t1, t2), torch.where(a.abs() <= h, -big, big))
    hi = torch.where(nz, torch.maximum(t1, t2), torch.where(a.abs() <= h, big, -big))
    tmin = lo.amax(-1).clamp(min=0.0)
    tmax = hi.amin(-1).clamp(max=1.0)
    cross = tmin <= tmax
    pr = lambda p: (p.abs() - h).clamp(min=0).norm(dim=-1)
    sx = torch.tensor([1.0, -1.0, -1.0, 1.0], device=a.device, dtype=a.dtype)
    sy = torch.tensor([1.0, 1.0, -1.0, -1.0], device=a.device, dtype=a.dtype)
    corners = torch.stack((sx * h[..., :1], sy * h[..., 1:2]), -1)                     # (...,4,2)
    dc = _seg_disc(a[..., None, :], b[..., None, :], corners).amin(-1)
    dist = torch.minimum(torch.minimum(pr(a), pr(b)), dc)
    return torch.where(cross, torch.zeros_like(dist), dist)


def leg_routes(st, rows, legs, inflate=0.27, inflate_min=None, V=16, K=24, tol=1e-3, edges=800):
    """Shortest route of leg `legs` (B,) of course `rows` (B,) from the obstacles' positions in st NOW (for a MovingTrackState:
    cyl_xy / box_pos as Track.advance left them; never velocities or future positions). Same problem as reference() with
    portal=1, reach=0 (gate centre to gate centre, the leg's own obstacles, same margins, polygons and height rule), but
    fixed-shape and free of GPU syncs, for use inside the simulation step:
    - Only tangent edges are built: from every node, the two corners of each polygon that are tangent from it, its own
      polygon's two neighbouring corners and the target. A shortest path among convex polygons uses only such edges, and of
      those leaving a corner only the ones that keep the corner's polygon on one side (the path bends round it). At most
      `edges` of these candidates are tested (fixed shape; dense 5+2-slot legs have <= ~750, so 800 drops none in practice,
      and dropping would only lengthen a route, never let it through an obstacle).
    - An edge is blocked where it comes closer than the obstacle's grown shape (disc of radius r + margin; box grown by the
      margin with round corners) by more than tol, instead of entering the circumscribed polygon. Routes therefore clear
      every obstacle by its margin (less tol) and may be up to ~2% of the margin closer than reference() routes, which
      stay outside the polygons.
    - Bellman-Ford runs K-1 rounds over the edge list, so routes have at most K-1 segments (real courses need <= ~16).
    Returns path (B,K,2) in the format of Track.ref (padded at the front with its first point) and ok (B,): a route was found
    (where not, callers keep their old route)."""
    from .track import leg_obstacles, per_leg
    from types import SimpleNamespace
    dev = st.gate_pos.device
    Bn = rows.shape[0]
    G = st.gate_yaw.shape[1]
    Cp, Bp = per_leg(st)
    sub = lambda x: x.index_select(0, rows)
    s = SimpleNamespace(cyl_xy=sub(st.cyl_xy), cyl_r=sub(st.cyl_r), cyl_on=sub(st.cyl_on), cyl_h=sub(st.cyl_h),
                        box_pos=sub(st.box_pos), box_half=sub(st.box_half), box_on=sub(st.box_on), box_yaw=sub(st.box_yaw),
                        gate_yaw=sub(st.gate_yaw))
    if inflate_min is None:
        mc, mb = torch.full_like(s.cyl_r, inflate), torch.full_like(s.box_yaw, inflate)
    else:
        mc, mb = obstacle_margins(s, inflate, inflate_min)
    ci = Cp * legs[:, None] + torch.arange(Cp, device=dev)                             # (B,Cp) slots of the leg
    bi = Bp * legs[:, None] + torch.arange(Bp, device=dev)
    g1 = lambda x, i: x.gather(1, i)
    g2 = lambda x, i: x.gather(1, i[..., None].expand(*i.shape, x.shape[-1]))
    cc, cr, cm, con, ch = g2(s.cyl_xy, ci), g1(s.cyl_r, ci), g1(mc, ci), g1(s.cyl_on, ci), g1(s.cyl_h, ci)
    bpos, bh, by, bm, bon = g2(s.box_pos, bi), g2(s.box_half, bi), g1(s.box_yaw, bi), g1(mb, bi), g1(s.box_on, bi)
    # ends of the leg and the height rule of reference()
    gp = st.gate_pos.index_select(0, rows)                                             # (B,G,3)
    dst = gp.gather(1, legs[:, None, None].expand(-1, 1, 3))[:, 0]
    prev = gp.gather(1, (legs - 1).clamp(min=0)[:, None, None].expand(-1, 1, 3))[:, 0]
    src = torch.where((legs > 0)[:, None], prev, st.start_pos.index_select(0, rows))
    zmin, zmax = torch.minimum(src[:, 2], dst[:, 2]), torch.maximum(src[:, 2], dst[:, 2])
    con = con & (-cm < zmax[:, None]) & (ch + cm > zmin[:, None])
    bon = bon & (bpos[..., 2] - bh[..., 2] - bm < zmax[:, None]) & (bpos[..., 2] + bh[..., 2] + bm > zmin[:, None])
    o = src[:, None, :2]                                                               # local origin: keeps float32 exact enough
    cc, bc, s2, d2 = cc - o, bpos[..., :2] - o, src[:, None, :2] - o, dst[:, None, :2] - o
    # nodes: source, the corners of every polygon (boxes first, as reference()), target
    poly = torch.cat((_poly_box(bc, bh[..., :2], by, bm[..., None, None, None], V), _poly_disc(cc, cr + cm, V)), 1)   # (B,O,V,2)
    pon = torch.cat((bon, con), 1)
    O = poly.shape[1]
    X = torch.cat((s2, poly.flatten(1, 2), d2), 1)                                     # (B,M,2)
    M = X.shape[1]
    T = M - 1
    cy, sy = by.cos(), by.sin()

    def to_box(p):                                                                     # (B,...,Bp,2) world -> box frame
        q = p - bc.view(Bn, *[1] * (p.dim() - 3), Bp, 2)
        c_, s_ = cy.view(Bn, *[1] * (p.dim() - 3), Bp), sy.view(Bn, *[1] * (p.dim() - 3), Bp)
        return torch.stack((q[..., 0] * c_ + q[..., 1] * s_, -q[..., 0] * s_ + q[..., 1] * c_), -1)

    def clear(a, b):
        """(B,E) segments -> (B,E) True where no switched-on obstacle's grown shape is entered by more than tol."""
        dc = _seg_disc(a[..., None, :], b[..., None, :], cc[:, None]) - (cr + cm)[:, None]           # (B,E,Cp)
        ok = ((dc > -tol) | ~con[:, None]).all(-1)
        if Bp:
            ab = to_box(a[:, :, None].expand(-1, -1, Bp, -1))
            bb = to_box(b[:, :, None].expand(-1, -1, Bp, -1))
            db = _seg_rect(ab, bb, bh[:, None, :, :2]) - bm[:, None]
            ok &= ((db > -tol) | ~bon[:, None]).all(-1)
        return ok

    valid = clear(X, X)                                                                # a point is a zero-length segment
    valid[:, 1:-1] &= pon.repeat_interleave(V, 1)
    # candidate edges of every node: 2 tangent corners per polygon, the polygon neighbours of a corner, the target
    w = poly[:, None] - X[:, :, None, None]                                            # (B,M,O,V,2)
    r = poly.mean(2)[:, None] - X[:, :, None]                                          # (B,M,O,2) towards the centre
    ang = torch.atan2(r[..., None, 0] * w[..., 1] - r[..., None, 1] * w[..., 0], (r[..., None, :] * w).sum(-1))
    base = 1 + V * torch.arange(O, device=dev)
    tan = torch.cat((ang.argmax(-1), ang.argmin(-1)), -1) + base.repeat(2)             # (B,M,2O) node indices
    k = torch.arange(M, device=dev)
    ko, kv = (k - 1).clamp(0, O * V - 1) // V, (k - 1).clamp(0, O * V - 1) % V
    nb = torch.stack((1 + ko * V + (kv + 1) % V, 1 + ko * V + (kv - 1) % V), 1)        # (M,2) polygon neighbours
    corner = (k >= 1) & (k < M - 1)
    nb = torch.where(corner[:, None], nb, torch.full_like(nb, T))
    tgt = torch.cat((tan, nb[None].expand(Bn, -1, -1), torch.full((Bn, M, 1), T, device=dev)), 2)    # (B,M,D)
    D = tgt.shape[2]
    src_i, dst_i = k.repeat_interleave(D)[None].expand(Bn, -1), tgt.reshape(Bn, M * D)
    a = X[:, :, None].expand(-1, -1, D, -1).reshape(Bn, M * D, 2)
    b = X.gather(1, dst_i[..., None].expand(-1, -1, 2))
    cand = valid.gather(1, src_i) & valid.gather(1, dst_i) & (dst_i != src_i) & (src_i < T)
    # a shortest path bends at a corner only round its own polygon: an edge leaving a corner u (other than to its polygon
    # neighbours) must keep both of u's neighbours on one side; such edges are the only ones worth testing
    pn = X.gather(1, nb[None].expand(Bn, -1, -1).reshape(Bn, M * 2, 1).expand(-1, -1, 2)).view(Bn, M, 2, 2)
    e = (b - a).view(Bn, M, D, 2)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    s1, s2 = cross(e, pn[:, :, None, 0] - X[:, :, None]), cross(e, pn[:, :, None, 1] - X[:, :, None])
    supp = (s1 * s2 >= -1e-6) | ~corner[None, :, None] | (torch.arange(D, device=dev) >= 2 * O)[None, None]
    cand &= supp.flatten(1)
    if edges and edges < M * D:                       # keep a fixed number of candidates (the rest are never on a shortest path)
        pick = cand.float().topk(edges, 1).indices
        src_i, dst_i, cand = src_i.gather(1, pick), dst_i.gather(1, pick), cand.gather(1, pick)
        a, b = a.gather(1, pick[..., None].expand(-1, -1, 2)), b.gather(1, pick[..., None].expand(-1, -1, 2))
    ok = clear(a, b) & cand
    wt = torch.where(ok, (b - a).norm(dim=-1), torch.full_like(ok, math.inf, dtype=a.dtype))
    # Bellman-Ford from the source over the edge list, K-1 rounds (routes on real courses have at most ~16 segments)
    d = torch.full((Bn, M), math.inf, device=dev)
    d[:, 0] = 0.0
    for _ in range(K - 1):
        d = d.scatter_reduce(1, dst_i, d.gather(1, src_i) + wt, "amin")
    # predecessors from the tight edges (d[u] + w == d[v] exactly: d[v] was computed by that very sum); positive weights,
    # so following them always reaches the source
    du = d.gather(1, src_i) + wt
    tight = (du == d.gather(1, dst_i)) & torch.isfinite(du)
    # float32 holds the node indices exactly; Apple GPUs before M3 have no 64-bit atomics for an integer scatter_reduce
    pred = torch.full((Bn, M), -1.0, device=dev).scatter_reduce(
        1, dst_i, torch.where(tight, src_i.float(), torch.full_like(wt, -1.0)), "amax").long()
    pred[:, 0] = 0
    node = torch.full((Bn,), T, dtype=torch.long, device=dev)
    seq = [node]
    for _ in range(K - 1):
        node = torch.where(node < 0, node, pred.gather(1, node.clamp(min=0)[:, None])[:, 0])     # -1 (no tight edge) sticks
        seq.append(node)
    seq = torch.stack(seq[::-1], 1)                                                    # (B,K), the source repeated in front
    found = torch.isfinite(d[:, T]) & (seq[:, 0] == 0)
    path = X.gather(1, seq.clamp(min=0)[..., None].expand(-1, -1, 2)) + o
    return path, found
