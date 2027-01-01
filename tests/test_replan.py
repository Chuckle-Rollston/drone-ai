"""Live route replanning on moving-obstacle courses (refpath.leg_routes, Track.replan, EnvCfg.route_replan).
Expected values come from closed-form tangent geometry, the independent grid search of test_refpath, and numpy brute force
(distances from densely sampled routes to exact discs and rounded rectangles, margins by explicit loops)."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_refpath import _one_gate, grid_length                                  # noqa: E402

from dronerl.env import EnvCfg, RaceEnv                                          # noqa: E402
from dronerl.refpath import leg_routes, reference                                # noqa: E402
from dronerl.track import Track, TrackCfg, TrackState                            # noqa: E402

CFG = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35)
ROUTE = dict(route_obs=6, route_step=2.5)


def _length(p):
    return float((p[1:] - p[:-1]).norm(dim=-1).sum())


def test_single_disc_closed_form():
    """A pole (r 0.3, margin 0.7) on the straight 12 m line: the route is two tangents and the arc round a 1.0 m disc,
    exactly 2 sqrt(6^2 - 1) + (pi - 2 acos(1/6)); the 16-gon corners make it at most 0.6 % longer, never shorter."""
    st = _one_gate([(6.0, 0.0, 0.3)])
    path, ok = leg_routes(st, torch.tensor([0]), torch.tensor([0]), inflate=0.7)
    exact = 2 * math.sqrt(35.0) + (math.pi - 2 * math.acos(1 / 6))
    assert bool(ok[0])
    assert exact - 1e-3 <= _length(path[0]) <= exact * 1.006
    assert torch.allclose(path[0, 0], torch.tensor([0.0, 0.0])) and torch.allclose(path[0, -1], torch.tensor([12.0, 0.0]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_scenes_against_grid(seed):
    """Three poles and a yawed box on one leg; length against an independent grid Dijkstra round the exact grown shapes."""
    g = np.random.default_rng(seed)
    infl = 0.27
    discs = [(g.uniform(4, 8), g.uniform(-1.5, 1.5), g.uniform(0.15, 0.4)) for _ in range(3)]
    bx = (g.uniform(4, 8), g.uniform(-1.5, 1.5), g.uniform(0.15, 0.5), g.uniform(0.25, 0.7), g.uniform(-3, 3))
    st = TrackState(gate_pos=torch.tensor([[[12.0, -0.2, 1.5]]]), gate_yaw=torch.zeros(1, 1),
                    cyl_xy=torch.tensor([[d[:2] for d in discs]], dtype=torch.float32),
                    cyl_r=torch.tensor([[d[2] for d in discs]], dtype=torch.float32), cyl_h=torch.full((1, 3), 5.0),
                    cyl_on=torch.ones(1, 3, dtype=torch.bool), box_pos=torch.tensor([[[bx[0], bx[1], 1.5]]], dtype=torch.float32),
                    box_half=torch.tensor([[[bx[2], bx[3], 2.0]]], dtype=torch.float32), box_yaw=torch.tensor([[bx[4]]], dtype=torch.float32),
                    box_on=torch.ones(1, 1, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.1, 1.5]]), start_yaw=torch.zeros(1),
                    n_gates=torch.tensor([1]), gate_last=torch.tensor([[1.0]]))
    path, ok = leg_routes(st, torch.tensor([0]), torch.tensor([0]), inflate=infl)
    ref = grid_length((0.0, 0.1), (12.0, -0.2), [(x, y, r + infl) for x, y, r in discs], [(*bx, infl)], (-1.0, -5.0), (13.0, 5.0))
    assert bool(ok[0])
    assert ref / 1.03 <= _length(path[0]) <= ref * 1.006       # grid overestimates by up to ~2.7 %, corners add up to 0.5 %


# ------------------------------------------------------------------ brute-force clearance on real courses
def _margins_np(st, i, inflate, inflate_min, slack=0.05):
    """Adaptive margins of course i by explicit loops (refpath module docstring)."""
    xy = np.concatenate((st.cyl_xy[i].numpy(), st.box_pos[i, :, :2].numpy()))
    r = np.concatenate((st.cyl_r[i].numpy(), np.linalg.norm(st.box_half[i, :, :2].numpy(), axis=1)))
    on = np.concatenate((st.cyl_on[i].numpy(), st.box_on[i].numpy()))
    m = np.full(len(xy), inflate)
    for a in range(len(xy)):
        d = min([np.linalg.norm(xy[a] - xy[b]) - r[a] - r[b] for b in range(len(xy)) if b != a and on[a] and on[b]] or [np.inf])
        m[a] = min(max(d / 2 - slack, inflate_min), inflate)
    C = st.cyl_xy.shape[1]
    return m[:C], m[C:]


def _clearances(st, i, leg, path, inflate, inflate_min, ns=400):
    """For leg `leg` of course i: (distance from the route to each switched-on obstacle's surface minus its margin), over the
    obstacles the height rule keeps. Route sampled every ~3 cm; boxes as exact rectangles, cylinders as exact discs."""
    mc, mb = _margins_np(st, i, inflate, inflate_min)
    C, B = st.cyl_r.shape[1] // st.gate_yaw.shape[1], st.box_yaw.shape[1] // st.gate_yaw.shape[1]
    p = path.numpy().astype(np.float64)
    t = np.linspace(0, 1, ns)
    pts = np.concatenate([a + t[:, None] * (b - a) for a, b in zip(p[:-1], p[1:])])
    z = st.gate_pos[i, :, 2].numpy()
    za = st.start_pos[i, 2].item() if leg == 0 else z[leg - 1]
    zmin, zmax = min(za, z[leg]), max(za, z[leg])
    out = []
    for s in range(C * leg, C * leg + C):
        m = mc[s]
        if st.cyl_on[i, s] and -m < zmax and st.cyl_h[i, s].item() + m > zmin:
            out.append(np.linalg.norm(pts - st.cyl_xy[i, s].numpy(), axis=1).min() - st.cyl_r[i, s].item() - m)
    for s in range(B * leg, B * leg + B):
        m = mb[s]
        bz, bh = st.box_pos[i, s, 2].item(), st.box_half[i, s, 2].item()
        if st.box_on[i, s] and bz - bh - m < zmax and bz + bh + m > zmin:
            c, sn = math.cos(st.box_yaw[i, s].item()), math.sin(st.box_yaw[i, s].item())
            q = pts - st.box_pos[i, s, :2].numpy()
            loc = np.stack((q[:, 0] * c + q[:, 1] * sn, -q[:, 0] * sn + q[:, 1] * c), 1)
            out.append(np.linalg.norm(np.maximum(np.abs(loc) - st.box_half[i, s, :2].numpy(), 0), axis=1).min() - m)
    return out


def test_replanned_routes_clear_current_obstacles_by_the_margin():
    """Moving courses, obstacles advanced to several times: every replanned leg of every course clears every obstacle of the
    leg, at its position at that time, by the adaptive margin (less 2 mm for float32 and the sampling)."""
    t = Track(24, "cpu", TrackCfg(**CFG, move_share=1.0, ref_path=True), seed=7)
    t.reset(torch.ones(24, dtype=torch.bool), torch.ones(24))
    st = t.state
    assert (st.cyl_mv[..., :2].norm(dim=-1) > 0).any()
    G = st.gate_yaw.shape[1]
    rows, legs = torch.arange(24).repeat_interleave(G), torch.arange(G).repeat(24)
    used = legs < st.n_gates[rows]
    rows, legs = rows[used], legs[used]
    worst, n = math.inf, 0
    for time_s in (0.0, 1.3, 4.7):
        t.advance(torch.full((24,), time_s))
        path, ok = leg_routes(st, rows, legs, 0.7, 0.35, K=24)
        assert ok.all()
        for j in range(len(rows)):
            c = _clearances(st, int(rows[j]), int(legs[j]), path[j], 0.7, 0.35)
            n += len(c)
            worst = min([worst] + c)
    assert n > 500
    assert worst >= -2e-3


def test_static_courses_route_unchanged():
    """On static courses the replanner finds the route reference() made with the layout (same length to 1e-4, every point
    within 3 cm: the polygons' corners), and an env with route_replan on a static course is bit-identical to one without."""
    t = Track(48, "cpu", TrackCfg(**CFG, ref_path=True), seed=8)
    t.reset(torch.ones(48, dtype=torch.bool), torch.ones(48))
    st = t.state
    r = reference(st, inflate=0.7, inflate_min=0.35)
    G = st.gate_yaw.shape[1]
    rows, legs = torch.arange(48).repeat_interleave(G), torch.arange(G).repeat(48)
    used = legs < st.n_gates[rows]
    path, ok = leg_routes(st, rows[used], legs[used], 0.7, 0.35)
    assert ok.all()
    L = (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(1)
    assert torch.allclose(L, r["leg_length"].flatten()[used], rtol=1e-4)
    from dronerl.refpath import polyline_dist
    rp = r["path"].flatten(0, 1)[used]
    tt = torch.linspace(0, 1, 30)
    smp = (path[:, :-1, None] + tt[:, None] * (path[:, 1:, None] - path[:, :-1, None])).flatten(1, 2)
    dev = torch.stack([polyline_dist(smp[:, k], rp) for k in range(smp.shape[1])], 1)
    assert dev.max() < 0.03
    # env level: static course, replanning on -> identical observations and routes
    outs = []
    for rp_n in (0, 5):
        e = RaceEnv(16, "cpu", EnvCfg(push_prob=0.0, route_replan=rp_n, bank_size=64, **ROUTE), TrackCfg(**CFG), seed=3)
        e.set_curriculum(1.0)
        torch.manual_seed(0)
        obs = []
        for _ in range(40):
            o, *_ = e.step(torch.rand(16, 4) * 2 - 1)
            obs.append(o)
        outs.append((torch.stack(obs), e.course.ref.clone()))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def _hover_env(n, replan, seed=2):
    e = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0, route_replan=replan, **ROUTE), TrackCfg(**CFG, move_share=1.0), seed=seed,
                auto_reset=False)
    e.fixed_difficulty = 1.0
    e.reset_mask(torch.ones(n, dtype=torch.bool))
    a = torch.zeros(n, 4)
    a[:, 0] = e.sim.hover_action()
    return e, a


def test_env_route_stays_clear_within_the_replan_interval():
    """In flight (hovering, the current leg set to random legs), at every step the routes of the current and next leg
    clear the obstacles' current positions by the margin, less what an obstacle can move since its env's last replan:
    peak speed |a| w times route_replan steps (plus 2 mm). Without replanning the same bound fails somewhere."""
    N, R = 12, 10
    worst = {}
    for replan in (R, 0):
        e, a = _hover_env(N, replan)
        g = torch.Generator().manual_seed(1)
        e.next_gate = (torch.rand(N, generator=g) * (e.goal - 1).float()).long()
        st = e.course.state
        vmax = torch.cat(((st.cyl_mv[..., :2].norm(dim=-1) * st.cyl_mv[..., 2].abs()).amax(1),
                          (st.box_mv[..., :2].norm(dim=-1) * st.box_mv[..., 2].abs()).amax(1)))
        vmax = torch.stack((vmax[:N], vmax[N:]), 1).amax(1)
        lo = math.inf
        for k in range(200):
            e.step(a)
            if k < R:                                                        # every env has been replanned once
                continue
            for i in range(N):
                leg = min(int(e.next_gate[i]), int(e.goal[i]) - 1)
                for l_ in {leg, min(leg + 1, int(e.goal[i]) - 1)}:
                    c = _clearances(st, i, l_, e.course.ref[i, l_], 0.7, 0.35, ns=60)
                    if c:
                        lo = min(lo, min(c) + float(vmax[i]) * R * e.cfg.dt)
        worst[replan] = lo
    assert worst[R] >= -2e-3
    assert worst[0] < -0.05


def test_masked_reset_and_replan_leave_other_envs_identical():
    e, a = _hover_env(16, 5)
    for _ in range(37):
        e.step(a)
    keep = {k: v.clone() for k, v in vars(e.course.state).items()}
    ref = e.course.ref.clone()
    mask = torch.arange(16) % 3 == 0
    e.reset_mask(mask)
    for k, v in vars(e.course.state).items():
        assert torch.equal(v[~mask], keep[k][~mask]), k
    assert torch.equal(e.course.ref[~mask], ref[~mask])
    # one replan step touches only its own rows (env i at tick i mod 5)
    ref = e.course.ref.clone()
    k = e._replan_tick % 5
    e._replan()
    others = torch.arange(16) % 5 != k
    assert torch.equal(e.course.ref[others], ref[others])
