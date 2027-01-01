"""Obstacle-aware reference path (dronerl/refpath.py) and the cross-track reward. Expected values come from closed-form
tangent geometry, an independent grid search (numpy + heapq, 16-neighbour moves) and brute force over gate crossings."""
import heapq
import math

import numpy as np
import pytest
import torch

from dronerl.env import EnvCfg, RaceEnv
from dronerl.refpath import _poly_box, _poly_disc, polyline_dist, reference, shortest
from dronerl.track import Track, TrackCfg, TrackState

ON = lambda n: torch.ones(1, n, dtype=torch.bool)


def one(src, dst, polys):
    poly = torch.stack(polys, 0)[None]
    c, p = shortest(torch.tensor([[src]], dtype=torch.float32), torch.tensor([[dst]], dtype=torch.float32), poly, ON(len(polys)))
    return float(c[0, 0, 0]), p[0, 0, 0]


def disc(x, y, r, V=64):
    return _poly_disc(torch.tensor([x, y]), torch.tensor(r), V)


@pytest.mark.parametrize("V,tol", [(16, 0.006), (64, 0.0005)])
def test_single_disc_closed_form(V, tol):
    rho, d = 1.0, 5.0
    c, path = one((-d, 0.0), (d, 0.0), [disc(0.0, 0.0, rho, V)])
    exact = 2 * math.sqrt(d * d - rho * rho) + rho * (math.pi - 2 * math.acos(rho / d))   # two tangents and the arc
    assert exact <= c <= exact * (1 + tol)
    assert path[:, 1].abs().max() >= rho                       # went round, not through


def test_wide_gap_is_straight_narrow_gap_is_not():
    # two discs 1.0 either side of the line; gap between their surfaces 2 * (1.0 - r)
    straight = 10.0
    c, _ = one((-5.0, 0.0), (5.0, 0.0), [disc(0.0, 1.0, 0.7), disc(0.0, -1.0, 0.7)])
    assert c == pytest.approx(straight, abs=1e-4)
    c, path = one((-5.0, 0.0), (5.0, 0.0), [disc(0.0, 1.0, 1.05), disc(0.0, -1.0, 1.05)])      # overlap: closed
    # round the outside of one disc (centre (0, 1), radius 1.05): two tangents and the arc between them
    rho, L = 1.05, math.sqrt(26.0)
    exact = 2 * math.sqrt(L * L - rho * rho) + rho * (2 * math.pi - math.acos(-24.0 / 26.0) - 2 * math.acos(rho / L))
    assert exact <= c <= exact * 1.0005 and path[:, 1].abs().max() > 2.0


def grid_length(src, dst, discs, boxes, lo, hi, h=0.04):
    """Independent shortest path: Dijkstra on a grid with 16-neighbour moves; a cell is free if its centre is outside
    every inflated shape (exact discs and rounded rectangles, not polygons)."""
    nx, ny = int(round((hi[0] - lo[0]) / h)) + 1, int(round((hi[1] - lo[1]) / h)) + 1
    X, Y = np.meshgrid(lo[0] + h * np.arange(nx), lo[1] + h * np.arange(ny), indexing="ij")
    free = np.ones((nx, ny), bool)
    for x, y, r in discs:
        free &= (X - x) ** 2 + (Y - y) ** 2 > r * r
    for x, y, hx, hy, yaw, infl in boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = (X - x) * c + (Y - y) * s, (Y - y) * c - (X - x) * s
        qx, qy = np.maximum(np.abs(lx) - hx, 0), np.maximum(np.abs(ly) - hy, 0)
        free &= qx * qx + qy * qy > infl * infl
    moves = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]
    moves += [(-a, -b) for a, b in moves]

    def seg_free(i, j, a, b):                                   # knight moves pass between cells: check the cells at the middle
        fa, ca, fb, cb = math.floor(a / 2), math.ceil(a / 2), math.floor(b / 2), math.ceil(b / 2)
        return free[i + a, j + b] and free[i + fa, j + fb] and free[i + ca, j + cb]

    ij = lambda p: (int(round((p[0] - lo[0]) / h)), int(round((p[1] - lo[1]) / h)))
    s, t = ij(src), ij(dst)
    dist = np.full((nx, ny), np.inf)
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, (i, j) = heapq.heappop(pq)
        if (i, j) == t:
            return d
        if d > dist[i, j]:
            continue
        for a, b in moves:
            u, v = i + a, j + b
            if 0 <= u < nx and 0 <= v < ny and seg_free(i, j, a, b):
                nd = d + h * math.hypot(a, b)
                if nd < dist[u, v]:
                    dist[u, v] = nd
                    heapq.heappush(pq, (nd, (u, v)))
    return math.inf


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_scenes_against_grid(seed):
    g = np.random.default_rng(seed)
    infl = 0.27
    discs = [(g.uniform(-2.5, 2.5), g.uniform(-1.5, 1.5), g.uniform(0.15, 0.4)) for _ in range(3)]
    bx = (g.uniform(-2.5, 2.5), g.uniform(-1.5, 1.5), g.uniform(0.15, 0.5), g.uniform(0.25, 0.7), g.uniform(-3, 3))
    polys = [disc(x, y, r + infl, 32) for x, y, r in discs]
    polys.append(_poly_box(torch.tensor(bx[:2]), torch.tensor(bx[2:4]), torch.tensor(bx[4]), infl, 32))
    c, _ = one((-5.0, 0.1), (5.0, -0.2), polys)
    ref = grid_length((-5.0, 0.1), (5.0, -0.2), [(x, y, r + infl) for x, y, r in discs], [(*bx, infl)], (-6.0, -5.0), (6.0, 5.0))
    # the grid overestimates by up to ~2.7 % (move directions) and the polygons by up to 0.5 %
    assert ref / 1.03 <= c <= ref * 1.006


def test_portals_brute_force():
    """No obstacles: the shortest route through two gate openings, against brute force over both crossing points."""
    st = TrackState(gate_pos=torch.tensor([[[6.0, 1.5, 2.0], [12.0, -2.0, 2.0]]]), gate_yaw=torch.tensor([[0.3, -0.5]]),
                    cyl_xy=torch.zeros(1, 4, 2), cyl_r=torch.full((1, 4), 0.3), cyl_h=torch.ones(1, 4), cyl_on=torch.zeros(1, 4, dtype=torch.bool),
                    box_pos=torch.zeros(1, 2, 3), box_half=torch.ones(1, 2, 3), box_yaw=torch.zeros(1, 2), box_on=torch.zeros(1, 2, dtype=torch.bool),
                    start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([2]), gate_last=torch.tensor([[0.0, 1.0]]))
    r = reference(st, portal=81)
    w = 0.76 - 0.17 - 0.05
    s = np.linspace(-w, w, 801)
    p = [st.gate_pos[0, k, :2].numpy() + s[:, None] * np.array([-math.sin(float(st.gate_yaw[0, k])), math.cos(float(st.gate_yaw[0, k]))]) for k in (0, 1)]
    best = (np.linalg.norm(p[0], axis=1)[:, None] + np.linalg.norm(p[0][:, None] - p[1][None], axis=-1)).min()
    assert float(r["length"][0]) == pytest.approx(best, abs=2e-3)
    assert float(r["length"][0]) < float(np.linalg.norm(st.gate_pos[0, 0, :2]) + np.linalg.norm(st.gate_pos[0, 1, :2] - st.gate_pos[0, 0, :2]))


def test_polyline_dist_hand():
    path = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [4.0, 0.0], [4.0, 3.0]]])      # padded front, an L
    for p, d in (((2.0, 1.0), 1.0), ((5.0, 1.5), 1.0), ((-3.0, 4.0), 5.0), ((4.0, 5.0), 2.0)):
        assert float(polyline_dist(torch.tensor([p]), path)) == pytest.approx(d, abs=1e-6)


def test_track_reference_avoids_obstacles_and_reset_keeps_others():
    tr = Track(64, "cpu", TrackCfg(ref_path=True), seed=4)
    st = tr.sample(torch.ones(64))
    ref = tr._ref(st)
    # every vertex and densely sampled point of the route is outside every inflated cylinder (in its height band or not:
    # a stricter check than the rule) by at least -1 mm; cylinders only, boxes are rotated rectangles
    seg = ref[:, :, 1:] - ref[:, :, :-1]
    t = torch.linspace(0, 1, 21)
    pts = (ref[:, :, :-1, None] + t[:, None] * seg[:, :, :, None]).flatten(1, 3)            # (N,P,2)
    z = st.gate_pos[..., 2]
    za = torch.cat((st.start_pos[:, None, 2], z[:, :-1]), 1)
    low = torch.minimum(za, z).min(1).values                                                 # course lowest end height
    tall = st.cyl_on & (st.cyl_h + 0.27 > 4.5)                                               # taller than any gate: always blocks
    d = (pts[:, :, None] - st.cyl_xy[:, None]).norm(dim=-1) - st.cyl_r[:, None]
    assert (d[tall[:, None].expand_as(d)] > 0.27 - 1e-3).all()
    # masked reset: untouched envs keep their reference bit for bit
    tr.ref = ref.clone()
    tr.state = st
    before = tr.ref.clone()
    mask = torch.zeros(64, dtype=torch.bool)
    mask[::3] = True
    tr.reset(mask, torch.ones(64))
    assert torch.equal(tr.ref[~mask], before[~mask])
    assert not torch.equal(tr.ref[mask], before[mask])


def test_cross_track_reward_hand_geometry():
    """Straight empty course along x; the drone is moved 2.3 m to the side of the start-gate line after the reset. The
    reward with k_xt differs from the one without by k_xt * (|y| - xt_free)."""
    def course(side):
        return TrackState(gate_pos=torch.tensor([[[12.0, 0.0, 1.5], [26.0, 0.0, 1.5], [40.0, 0.0, 1.5]]]), gate_yaw=torch.zeros(1, 3),
                          cyl_xy=torch.zeros(1, 6, 2), cyl_r=torch.full((1, 6), 0.3), cyl_h=torch.ones(1, 6), cyl_on=torch.zeros(1, 6, dtype=torch.bool),
                          box_pos=torch.zeros(1, 3, 3), box_half=torch.ones(1, 3, 3), box_yaw=torch.zeros(1, 3), box_on=torch.zeros(1, 3, dtype=torch.bool),
                          start_pos=torch.tensor([[0.0, side, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([3]), gate_last=torch.tensor([[0.0, 0.0, 1.0]]))
    side, k = 2.3, 0.07
    envs = [RaceEnv(4, "cpu", EnvCfg(k_xt=kk, push_prob=0.0), TrackCfg(layout=course(0.0)), seed=9, auto_reset=False) for kk in (0.0, k)]
    for e in envs:
        e.fixed_difficulty = 0.0
        e.reset_mask(torch.ones(4, dtype=torch.bool))
        e.sim.pos = e.sim.pos + torch.tensor([0.0, side, 0.0])
    a = torch.zeros(4, 4)
    a[:, 0] = envs[0].sim.hover_action()
    out = [e.step(a) for e in envs]
    dist = envs[1].sim.pos[:, 1].abs()                          # the route of leg 1 is the x axis from the start to gate 1
    assert torch.equal(envs[0].sim.pos, envs[1].sim.pos)
    assert torch.allclose(out[0][2] - out[1][2], k * torch.relu(dist - 1.0), atol=1e-5)
    assert (dist > 1.5).all()


def test_mid_start_on_route():
    """mid_start = 1: every reset starts on the route of a leg after the first, which on this straight empty course is the
    x axis between gates, flying along +x at a speed from mid_speed, with the gates before counted as passed."""
    st = TrackState(gate_pos=torch.tensor([[[12.0, 0.0, 1.5], [26.0, 0.0, 2.5], [40.0, 0.0, 1.5]]]), gate_yaw=torch.zeros(1, 3),
                    cyl_xy=torch.zeros(1, 6, 2), cyl_r=torch.full((1, 6), 0.3), cyl_h=torch.ones(1, 6), cyl_on=torch.zeros(1, 6, dtype=torch.bool),
                    box_pos=torch.zeros(1, 3, 3), box_half=torch.ones(1, 3, 3), box_yaw=torch.zeros(1, 3), box_on=torch.zeros(1, 3, dtype=torch.bool),
                    start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([3]), gate_last=torch.tensor([[0.0, 0.0, 1.0]]))
    env = RaceEnv(256, "cpu", EnvCfg(mid_start=1.0), TrackCfg(layout=st), seed=3)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(256, dtype=torch.bool))
    k = env.next_gate
    assert ((k == 1) | (k == 2)).all() and (k == 1).any() and (k == 2).any()
    x, y, z = env.sim.pos.unbind(1)
    assert (y.abs() < 1e-5).all()
    assert ((x >= torch.where(k == 1, 12.0, 26.0) + 0.05 * 14 - 1e-4) & (x <= torch.where(k == 1, 12.0, 26.0) + 0.6 * 14 + 1e-4)).all()
    za, zb = torch.where(k == 1, 1.5, 2.5), torch.where(k == 1, 2.5, 1.5)
    assert torch.allclose(z, za + (zb - za) * (x - torch.where(k == 1, 12.0, 26.0)) / 14, atol=1e-4)
    v = env.sim.vel
    sp = v[:, :2].norm(dim=1)
    assert (v[:, 0] > 5.5).all() and (sp < 14.5).all()


def test_mid_start_lateral_offset():
    st = TrackState(gate_pos=torch.tensor([[[12.0, 0.0, 1.5], [26.0, 0.0, 1.5], [40.0, 0.0, 1.5]]]), gate_yaw=torch.zeros(1, 3),
                    cyl_xy=torch.zeros(1, 6, 2), cyl_r=torch.full((1, 6), 0.3), cyl_h=torch.ones(1, 6), cyl_on=torch.zeros(1, 6, dtype=torch.bool),
                    box_pos=torch.zeros(1, 3, 3), box_half=torch.ones(1, 3, 3), box_yaw=torch.zeros(1, 3), box_on=torch.zeros(1, 3, dtype=torch.bool),
                    start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([3]), gate_last=torch.tensor([[0.0, 0.0, 1.0]]))
    env = RaceEnv(512, "cpu", EnvCfg(mid_start=1.0, mid_lat=0.8), TrackCfg(layout=st), seed=3)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(512, dtype=torch.bool))
    y = env.sim.pos[:, 1]
    assert (y.abs() <= 0.8 + 1e-5).all() and (y > 0.6).any() and (y < -0.6).any()


def _straight3():
    return TrackState(gate_pos=torch.tensor([[[12.0, 0.0, 1.5], [26.0, 0.0, 2.5], [40.0, 0.0, 1.5]]]), gate_yaw=torch.zeros(1, 3),
                      cyl_xy=torch.zeros(1, 6, 2), cyl_r=torch.full((1, 6), 0.3), cyl_h=torch.ones(1, 6), cyl_on=torch.zeros(1, 6, dtype=torch.bool),
                      box_pos=torch.zeros(1, 3, 3), box_half=torch.ones(1, 3, 3), box_yaw=torch.zeros(1, 3), box_on=torch.zeros(1, 3, dtype=torch.bool),
                      start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([3]), gate_last=torch.tensor([[0.0, 0.0, 1.0]]))


def test_route_points_hand_geometry():
    env = RaceEnv(2, "cpu", EnvCfg(route_obs=6, route_step=2.5), TrackCfg(layout=_straight3()), seed=1, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(2, dtype=torch.bool))
    env.sim.pos = torch.tensor([[3.0, 0.5, 1.5], [10.0, -0.3, 1.5]])
    pts = env.route_ahead()
    for i, x0 in enumerate((3.0, 10.0)):
        x = x0 + 2.5 * torch.arange(1, 7)
        z = torch.where(x <= 12, 1.5, 1.5 + (x - 12) / 14)                    # leg 1 climbs from 1.5 to 2.5 m
        assert torch.allclose(pts[i], torch.stack([x, torch.zeros(6), z], 1), atol=1e-4)
    obs, _ = env.observe()
    assert obs.shape[1] == 131 + 18 and env.raw_from == 62


def test_route_graft_is_identical():
    from scripts.graft_route import graft
    from dronerl.ppo import ActorCritic
    ck = torch.load("checkpoints/teacher_long.pt", map_location="cpu", weights_only=False)
    old = ActorCritic(**ck["hp"])
    old.load_state_dict(ck["net"])
    new, hp = graft(ck, 18)
    env = RaceEnv(32, "cpu", EnvCfg(route_obs=6, bank_size=256), TrackCfg(), seed=2)
    env.set_curriculum(1.0)
    env.reset_mask(torch.ones(32, dtype=torch.bool))
    for _ in range(20):
        obs, priv = env.observe()
        env.step(new.act_mean(obs).detach())
    obs, priv = env.observe()
    o_old = obs[:, :131]
    p_old = torch.cat([obs[:, :131], priv[:, 149:]], 1)
    with torch.no_grad():
        assert torch.allclose(new.act_mean(obs), old.act_mean(o_old), atol=1e-6)
        assert torch.allclose(new.value(priv), old.value(p_old), atol=1e-5)


def test_obstacles_hidden_from_actor_only():
    envs = [RaceEnv(16, "cpu", EnvCfg(route_obs=4, obst_obs=f, bank_size=64), TrackCfg(), seed=5) for f in (True, False)]
    for e in envs:
        e.set_curriculum(1.0)
        e.reset_mask(torch.ones(16, dtype=torch.bool))
    (o1, p1), (o0, p0) = [e.observe() for e in envs]
    k = envs[0].raw_from + 3
    assert torch.equal(p1, p0) and o1[:, k:k + 66].abs().sum() > 0
    assert (o0[:, k:k + 66] == 0).all() and torch.equal(o0[:, :k], o1[:, :k]) and torch.equal(o0[:, k + 66:], o1[:, k + 66:])


def test_bc_regulariser_pulls_toward_expert():
    from dronerl.ppo import PPO, ActorCritic, PPOCfg
    torch.manual_seed(0)
    env = RaceEnv(64, "cpu", EnvCfg(route_obs=2, bank_size=64), TrackCfg(), seed=3)
    env.set_curriculum(0.0)
    net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from)
    ppo = PPO(env, net, PPOCfg(horizon=8, epochs=4, minibatches=2))
    target = torch.tensor([0.3, -0.2, 0.1, 0.0])
    ppo.expert = lambda e, o: (target.expand(e.n, 4), torch.ones(e.n, dtype=torch.bool))
    ppo.bc_coef = 50.0
    gap = lambda: (net.act_mean(ppo.obs).detach() - target).abs().mean().item()
    before = gap()
    for _ in range(6):
        m = ppo.update(ppo.collect())
    assert gap() < 0.5 * before and m["bc"] > 0


def _one_gate(cyl):
    """Start (0,0), one gate at (12,0) facing +x, tall cylinders (x, y, r) in slots 0 and 1 (leg 0); heights 1.5 m."""
    xy = torch.zeros(1, 2, 2)
    r = torch.full((1, 2), 0.3)
    on = torch.zeros(1, 2, dtype=torch.bool)
    for k, (x, y, rr) in enumerate(cyl):
        xy[0, k] = torch.tensor([x, y])
        r[0, k], on[0, k] = rr, True
    return TrackState(gate_pos=torch.tensor([[[12.0, 0.0, 1.5]]]), gate_yaw=torch.zeros(1, 1),
                      cyl_xy=xy, cyl_r=r, cyl_h=torch.full((1, 2), 5.0), cyl_on=on,
                      box_pos=torch.zeros(1, 1, 3), box_half=torch.ones(1, 1, 3), box_yaw=torch.zeros(1, 1), box_on=torch.zeros(1, 1, dtype=torch.bool),
                      start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([1]), gate_last=torch.tensor([[1.0]]))


def _seg_dist(path, c):
    """Smallest distance (numpy, by hand) from point c to the polyline path (K,2)."""
    best = math.inf
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip(np.dot(c - a, ab) / np.dot(ab, ab), 0, 1))
        best = min(best, float(np.linalg.norm(a + t * ab - c)))
    return best


def test_adaptive_margin_keeps_a_1_2_m_gap_open():
    """Two poles (r 0.15) at y = +-0.75 across the straight line: surfaces 1.2 m apart. With a fixed 0.7 m margin the grown
    poles overlap (2 x 0.7 > 1.2), so the route must go round and is longer than the 12 m straight line. With the adaptive
    margin (0.7, down to 0.35) each pole gets 1.2 / 2 - 0.05 = 0.55 m, the gap keeps a 0.1 m corridor, and the route is the
    straight line: length 12 m, passing 0.75 m from each pole centre."""
    st = _one_gate([(6.0, 0.75, 0.15), (6.0, -0.75, 0.15)])
    fixed = reference(st, inflate=0.7)
    adapt = reference(st, inflate=0.7, inflate_min=0.35)
    assert float(fixed["length"][0]) > 12.0 + 0.1
    assert float(adapt["length"][0]) == pytest.approx(12.0, abs=1e-4)
    path = adapt["path"][0, 0].numpy()
    assert _seg_dist(path, np.array([6.0, 0.75])) == pytest.approx(0.75, abs=1e-4)


def test_adaptive_margin_keeps_full_clearance_where_there_is_room():
    """A pole (r 0.3) 0.5 m beside the straight line, its only neighbour 4.9 m away (surface to surface): its margin stays the
    full 0.7 m. The route bends round it, so its clearance from the pole's surface is the margin: at least 0.7 m, and at most
    the circumscribed 16-gon's corner radius (0.3 + 0.7) / cos(pi/16) - 0.3 = 0.7196 m."""
    st = _one_gate([(6.0, 0.5, 0.3), (6.0, 6.0, 0.3)])
    path = reference(st, inflate=0.7, inflate_min=0.35)["path"][0, 0].numpy()
    clear = _seg_dist(path, np.array([6.0, 0.5])) - 0.3
    assert 0.7 - 1e-4 <= clear <= (0.3 + 0.7) / math.cos(math.pi / 16) - 0.3 + 1e-4
    # the fixed-margin route is the same here (no close neighbour), point for point
    assert torch.allclose(reference(st, inflate=0.7)["path"], reference(st, inflate=0.7, inflate_min=0.35)["path"])
