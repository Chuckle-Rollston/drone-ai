"""Hard courses (24 Dec 2026): multi-loop power loops (the three-gate loop chained, separate gates), 180-degree hairpins, long
tracks, and moving-capable states with elements. Pass rules on hand-built layouts and paths (hand geometry); generator output
checked against hand formulas and against the course before the element was added."""
import math

import pytest
import torch

from dronerl.course import Reason
from dronerl.track import (Track, TrackCfg, TrackState, element_runs, hairpin_legs, per_leg, pl3_legs, split_legs)

Z = 2.5
OUTER = 2 * (0.76 + 0.20)                     # outer frame width: centre spacing of touching frames


def _state(gates, yaws, start=(0.0, 0.0, Z)):
    G = len(gates)
    z = lambda *s: torch.zeros(1, *s)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=torch.tensor([yaws]), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2,
                      cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3), box_half=z(G, 3) + 0.3,
                      box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([start]),
                      start_yaw=z(), n_gates=torch.tensor([G]), gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))


def _fly(st, pts, ng0=0):
    """Walk the course's check along pts; returns (gates passed, first failure reason or 0)."""
    t = Track(1, "cpu", TrackCfg(layout=st, bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8)))
    ng = torch.tensor([ng0])
    for i in range(len(pts) - 1):
        out = t.check(pts[i:i + 2][None], ng)
        if bool(out["crashed"] | out["missed"]):
            return int(ng), int(out["reason"])
        ng = ng + out["passed"].long()
    return int(ng), 0


def _line(a, b, step=0.05):
    a, b = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    n = max(2, int((b - a).norm() / step) + 1)
    return a + (b - a) * torch.linspace(0, 1, n)[:, None]


def _corkscrew(h, y0, y1, xc=10.3, step=0.03):
    """One vertical circle of diameter h, bottom at (xc, y0, Z): +x at the bottom, -x over the top, y sliding from y0 to y1."""
    R = h / 2
    n = int(2 * math.pi * R / step) + 2
    th = torch.linspace(-math.pi / 2, 1.5 * math.pi, n)
    f = (th - th[0]) / (2 * math.pi)
    return torch.stack((xc + R * th.cos(), y0 + (y1 - y0) * f, Z + R + R * th.sin()), 1)


# ------------------------------------------------------------------ multi-loop: pass rules
def _mloop(h, a, side, L):
    """Gate x at (10, 0, Z); loop i: top (10, side (i - 1/2) a, Z + h) facing -x, bottom (10, side i a, Z) facing +x; finish 15 m on."""
    gates, yaws = [(10.0, 0.0, Z)], [0.0]
    for i in range(1, L + 1):
        gates += [(10.0, side * (i - 0.5) * a, Z + h), (10.0, side * i * a, Z)]
        yaws += [math.pi, 0.0]
    gates.append((25.0, side * L * a, Z))
    yaws.append(0.0)
    return _state(gates, yaws)


@pytest.mark.parametrize("h,a,side,L", [(1.92, 1.92, 1, 2), (3.0, 2.5, -1, 2), (2.5, 4.0, 1, 3), (4.0, 1.92, -1, 3)])
def test_multiloop_corkscrew_passes_every_gate(h, a, side, L):
    # each circle crosses x = 10 over the top within 0.07 m of the top gate's centre height and ~0.05 a sideways of its centre
    # (test_pl3: the same circle), then comes down through the next bottom gate: 2 L + 2 gates pass
    pts = [_line((4.0, 0.0, Z), (10.3, 0.0, Z))]
    for i in range(L):
        pts.append(_corkscrew(h, side * i * a, side * (i + 1) * a)[1:])
    pts.append(_line((10.3, side * L * a, Z), (27.0, side * L * a, Z))[1:])
    assert _fly(_mloop(h, a, side, L), torch.cat(pts)) == (2 * L + 2, 0)


def test_leaving_after_one_loop_does_not_reach_the_finish():
    """One loop, then straight on through the finish's opening: the next gate is the second top gate, so the finish crossing does
    not count (only 3 gates)."""
    st = _mloop(3.0, 3.0, 1, 2)
    pts = torch.cat((_line((4.0, 0.0, Z), (10.3, 0.0, Z)), _corkscrew(3.0, 0.0, 3.0)[1:], _line((10.3, 3.0, Z), (27.0, 6.0, Z))[1:]))
    ng, _ = _fly(st, pts)
    assert ng == 3


def test_second_top_gate_flown_forwards_is_backwards():
    st = _mloop(3.0, 3.0, 1, 2)
    zt = Z + 3.0
    assert _fly(st, _line((8.0, 4.5, zt), (12.0, 4.5, zt)), ng0=3)[1] == Reason.BACKWARDS
    assert _fly(st, _line((12.0, 4.5, zt), (8.0, 4.5, zt)), ng0=3) == (4, 0)


def test_multiloop_detection():
    x, last, L = element_runs(_mloop(3.0, 3.0, 1, 3))
    assert (int(x), int(last), int(L)) == (0, 6, 3)
    st = _mloop(3.0, 3.0, 1, 1)                                   # the three-gate loop: one loop
    assert tuple(int(v) for v in element_runs(st)) == (0, 2, 1)
    assert not hairpin_legs(st).any() and not split_legs(st).any()


# ------------------------------------------------------------------ hairpin: pass rules
def _hairpin(lat):
    """A at (10, 0, Z) facing +x; B at (10, lat, Z) facing -x; finish at (-5, lat, Z) facing -x."""
    return _state([(10.0, 0.0, Z), (10.0, lat, Z), (-5.0, lat, Z)], [0.0, math.pi, math.pi])


def _u_turn(lat, x0=10.5, step=0.03):
    """Half circle of radius lat / 2 beyond the gates from (x0, 0) to (x0, lat) at height Z."""
    R = lat / 2                                                   # signed: negative lat turns the other way
    n = int(math.pi * abs(R) / step) + 2
    th = torch.linspace(-math.pi / 2, math.pi / 2, n)
    return torch.stack((x0 + abs(R) * th.cos(), R + R * th.sin(), torch.full_like(th, Z)), 1)


@pytest.mark.parametrize("lat", [2.0, 3.5, 5.0, 8.0, -2.0, -6.0])
def test_hairpin_u_turn_passes_both_and_the_finish(lat):
    pts = torch.cat((_line((2.0, 0.0, Z), (10.5, 0.0, Z)), _u_turn(lat)[1:], _line((10.5, lat, Z), (-7.0, lat, Z))[1:]))
    assert _fly(_hairpin(lat), pts) == (3, 0)


def test_hairpin_back_through_a_is_backwards():
    pts = torch.cat((_line((2.0, 0.0, Z), (11.5, 0.0, Z)), _line((11.5, 0.0, Z), (7.0, 0.0, Z))[1:]))
    assert _fly(_hairpin(4.0), pts) == (1, Reason.BACKWARDS)


def test_hairpin_round_the_outside_of_b_is_a_miss():
    """Back across the gates' plane going -x 1.5 m beyond B's side (y = lat + 1.5, inside miss_lateral 3 m): MISSED_GATE."""
    lat = 4.0
    pts = torch.cat((_line((2.0, 0.0, Z), (11.0, 0.0, Z)), _line((11.0, 0.0, Z), (11.0, lat + 1.5, Z))[1:],
                     _line((11.0, lat + 1.5, Z), (8.0, lat + 1.5, Z))[1:]))
    assert _fly(_hairpin(lat), pts) == (1, Reason.MISSED_GATE)


def test_b_flown_forwards_is_backwards():
    assert _fly(_hairpin(4.0), _line((8.0, 4.0, Z), (12.0, 4.0, Z)), ng0=1)[1] == Reason.BACKWARDS


def test_hairpin_detection():
    for lat in (2.0, 5.0, 8.0, -8.2):
        st = _hairpin(lat)
        assert hairpin_legs(st)[0].tolist() == [False, True, False]
        assert pl3_legs(st)[0, 1] and not split_legs(st).any()
        assert int(element_runs(st)[0]) == -1                    # not a loop
    assert not hairpin_legs(_hairpin(8.6)).any()                  # beyond 8.5 m: an ordinary leg


# ------------------------------------------------------------------ generator: multi-loop
def _pl3_ok_by_hand(h, tw=4.0, g=9.81):
    r = h / 2
    v = math.sqrt((tw - 1) * g * r)                               # thrust at the bottom: v^2 / r + g <= tw g
    return v / r <= 12.0 and g * r <= v * v


@pytest.fixture(scope="module")
def mloop_bank():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=14, mloop_share=1.0, mloop_room=True)
    t = Track(96, "cpu", cfg, seed=7)
    return t.sample(torch.ones(96))


def test_multiloop_generator_geometry(mloop_bank):
    st = mloop_bank
    x, last, L = element_runs(st)
    has = x >= 0
    assert has.float().mean() > 0.5                               # most courses fit one
    assert set(L[has].tolist()) <= {2, 3} and {2, 3} <= set(L[has].tolist())
    assert (st.n_gates[has] <= 14).all()
    C, B = per_leg(st)
    for i in torch.nonzero(has)[:, 0].tolist():
        k, n_l = int(x[i]), int(L[i])
        assert 1 <= k and k + 2 * n_l <= int(st.n_gates[i]) - 2   # not the first gate, the finish comes after the element
        P, Y = st.gate_pos[i], st.gate_yaw[i]
        d = torch.tensor([math.cos(Y[k]), math.sin(Y[k])])
        lft = torch.tensor([-d[1], d[0]])
        rel = P[k:k + 2 * n_l + 1, :2] - P[k, :2]
        along, side = rel @ d, rel @ lft
        assert along.abs().max() < 1e-3                           # every gate in x's plane
        s = side[2] / 1.0                                         # one loop's drift (signed)
        assert OUTER - 1e-3 <= abs(float(s)) <= 4.0 + 1e-3
        h = float(P[k + 1, 2] - P[k, 2])
        assert OUTER - 1e-3 <= h <= 4.0 + 1e-3 and _pl3_ok_by_hand(h)
        for j in range(1, n_l + 1):
            top, bot = k + 2 * j - 1, k + 2 * j
            assert float(side[2 * j]) == pytest.approx(j * float(s), abs=1e-3)
            assert float(side[2 * j - 1]) == pytest.approx((j - 0.5) * float(s), abs=1e-3)
            assert float(P[bot, 2]) == pytest.approx(float(P[k, 2]), abs=1e-4)
            assert float(P[top, 2]) == pytest.approx(float(P[k, 2]) + h, abs=1e-4)
            assert math.cos(float(Y[top] - Y[k])) == pytest.approx(-1.0, abs=1e-5)
            assert math.cos(float(Y[bot] - Y[k])) == pytest.approx(1.0, abs=1e-5)
            assert float(P[top, 2]) + OUTER / 2 <= 8.0 - 0.1 + 1e-4   # under the ceiling
        # the exit leg: at least 6 m, meeting the next gate's heading within 60 deg
        e = P[k + 2 * n_l + 1, :2] - P[k + 2 * n_l, :2]
        yn = float(Y[k + 2 * n_l + 1])
        assert float(e.norm()) >= 6.0 - 1e-3
        assert float(e @ torch.tensor([math.cos(yn), math.sin(yn)])) / float(e.norm()) >= math.cos(math.radians(60)) - 1e-4
        # no obstacle within its radius + 1.5 m (plan) of any element gate
        xy = torch.cat((st.cyl_xy[i], st.box_pos[i, :, :2]))
        R = torch.cat((st.cyl_r[i], st.box_half[i, :, :2].norm(dim=-1)))
        on = torch.cat((st.cyl_on[i], st.box_on[i]))
        dist = torch.cdist(xy[on], P[k:k + 2 * n_l + 1, :2])
        assert (dist >= R[on][:, None] + 1.5 - 1e-3).all()
        # the element's new legs carry no obstacles
        for leg in range(k + 1, k + 2 * n_l + 1):
            assert not st.cyl_on[i, C * leg:C * leg + C].any() and not st.box_on[i, B * leg:B * leg + B].any()


def test_multiloop_and_three_gate_loop_never_share_a_course():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=14, pl3_share=0.5, pl3_room=True,
                   mloop_share=1.0, mloop_room=True)
    st = Track(64, "cpu", cfg, seed=9).sample(torch.ones(64))
    el = pl3_legs(st) & ~split_legs(st) & ~hairpin_legs(st)
    runs = (el[:, 1:] & ~el[:, :-1]).sum(1) + el[:, 0].long()    # number of separate loop elements per course
    assert runs.max() <= 1
    L = element_runs(st)[2]
    assert (L == 1).any() and (L >= 2).any()


# ------------------------------------------------------------------ generator: hairpin (compared with the course before)
def test_hairpin_against_the_course_before():
    from dronerl.coursegen import add_hairpin
    base = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=10, hp_room=True)
    t = Track(8, "cpu", TrackCfg(**base), seed=11)
    st0 = t.sample(torch.ones(128))
    cfg = TrackCfg(**base, hp_share=1.0)
    gen = torch.Generator().manual_seed(5)
    st = add_hairpin(st0, cfg, gen)
    hp = hairpin_legs(st)
    has = hp.any(1)
    assert has.float().mean() > 0.5
    assert (st.n_gates == st0.n_gates + has.long()).all()
    assert (st.gate_pos[~has] == st0.gate_pos[~has]).all()
    C, B = per_leg(st)
    for i in torch.nonzero(has)[:, 0].tolist():
        b = int(hp[i].float().argmax())                           # column of B; A is b - 1
        a = b - 1
        n0 = int(st0.n_gates[i])
        P0, Y0, P, Y = st0.gate_pos[i], st0.gate_yaw[i], st.gate_pos[i], st.gate_yaw[i]
        assert 1 <= a <= n0 - 2
        assert torch.equal(P[:b], P0[:b]) and torch.equal(Y[:b], Y0[:b])   # up to A unchanged
        d = torch.tensor([math.cos(Y0[a]), math.sin(Y0[a])])
        lft = torch.tensor([-d[1], d[0]])
        rel = P[b, :2] - P[a, :2]
        lat, along = float(rel @ lft), float(rel @ d)
        assert 2.0 - 1e-3 <= abs(lat) <= 8.0 + 1e-3 and -1.0 - 1e-3 <= along <= 2.0 + 1e-3
        assert abs(float(P[b, 2] - P[a, 2])) <= 1.0 + 1e-4
        assert math.cos(float(Y[b] - Y[a])) <= math.cos(math.radians(160)) + 1e-5   # B faces back within 20 deg
        # the rest of the course moved rigidly: old gate j (j > a) is new gate j + 1, A's old place maps to B
        old = torch.cat((P0[a:a + 1, :2], P0[a + 1:n0, :2]))
        new = torch.cat((P[b:b + 1, :2], P[b + 1:n0 + 1, :2]))
        assert torch.allclose(torch.cdist(old, old), torch.cdist(new, new), atol=2e-3)
        assert torch.allclose(P0[a + 1:n0, 2], P[b + 1:n0 + 1, 2])
        dy = torch.remainder(Y[b + 1:n0 + 1] - Y0[a + 1:n0] + math.pi, 2 * math.pi) - math.pi
        assert float(dy.max() - dy.min()) < 1e-4                 # every moved gate turned by the same angle
        # the leg after B leaves away from the approach side: its first gate lies further out than B (relative to A's line)
        out = float((P[b + 1, :2] - P[a, :2]) @ lft) * math.copysign(1.0, lat)
        assert out > abs(lat)
        # moved obstacles keep their distances to their own leg's end gate
        for leg in range(a + 1, n0):
            o0, o1 = st0.cyl_xy[i, C * leg:C * leg + C], st.cyl_xy[i, C * (leg + 1):C * (leg + 1) + C]
            on = st.cyl_on[i, C * (leg + 1):C * (leg + 1) + C]
            dd0 = (o0 - P0[leg, :2]).norm(dim=-1)
            dd1 = (o1 - P[leg + 1, :2]).norm(dim=-1)
            assert torch.allclose(dd0[on], dd1[on], atol=2e-3)


def test_hairpin_generator_in_a_track():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=12, hp_share=1.0, hp_room=True,
                   split_share=0.5, split_room=True, pl3_share=0.5, pl3_room=True, split_pl3=True)
    st = Track(64, "cpu", cfg, seed=13).sample(torch.ones(64))
    hp = hairpin_legs(st)
    assert hp.any(1).float().mean() > 0.4 and hp.sum(1).max() <= 1
    # a hairpin never touches another element: neither A nor B is a gate of a loop or split-S leg
    el = (pl3_legs(st) & ~hp)
    gates_el = el | torch.cat((el[:, 1:], torch.zeros_like(el[:, :1])), 1)
    b = hp.float().argmax(1)
    rows = torch.nonzero(hp.any(1))[:, 0]
    assert not gates_el[rows, b[rows]].any() and not gates_el[rows, b[rows] - 1].any()


# ------------------------------------------------------------------ long tracks, default off
def test_long_share_draws_long_courses():
    cfg = TrackCfg(gen=1, max_gates=20, long_share=1.0, long_gates=(15, 20))
    n = Track(8, "cpu", cfg, seed=1).sample(torch.rand(64)).n_gates
    assert n.min() >= 15 and n.max() <= 20
    cfg = TrackCfg(gen=1, max_gates=20, long_share=0.5, long_gates=(15, 20), gates_hi=8)
    n = Track(8, "cpu", cfg, seed=2).sample(torch.ones(128)).n_gates
    assert ((n <= 8) | (n >= 15)).all() and (n <= 8).any() and (n >= 15).any()


def test_defaults_are_off_and_unchanged():
    c = TrackCfg()
    assert c.mloop_share == 0 and c.hp_share == 0 and c.long_share == 0 and c.gates_hi == 0
    assert not c.mloop_room and not c.hp_room
    base = dict(gen=1, leg_cyl=5, leg_box=2, max_gates=10, pl3_share=0.5, split_share=0.5, pl3_room=True, split_room=True)
    a = Track(4, "cpu", TrackCfg(**base), seed=3).sample(torch.ones(32))
    b = Track(4, "cpu", TrackCfg(**base, mloop_loops=(2, 2), hp_lat=(3.0, 3.0), long_gates=(9, 9)), seed=3).sample(torch.ones(32))
    for k, v in vars(a).items():
        assert torch.equal(v, getattr(b, k)), k


# ------------------------------------------------------------------ moving-capable states
def test_static_obstacles_stay_put_after_elements_in_a_moving_batch():
    """With moving obstacles on part of the batch every course is a MovingTrackState; a split-S or hairpin turns its course's
    obstacles, and Track.advance recomputes positions from the motion centres: still obstacles must stay where they were put."""
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=12, move_share=0.4, split_share=1.0,
                   split_room=True, hp_share=1.0, hp_room=True)
    t = Track(48, "cpu", cfg, seed=4)
    t.reset(torch.ones(48, dtype=torch.bool), torch.ones(48))
    st = t.state
    still = st.cyl_mv[..., :2].abs().sum(-1) == 0
    before = st.cyl_xy.clone()
    t.advance(torch.full((48,), 3.7))
    assert torch.equal(t.state.cyl_xy[still], before[still])
    moving = (st.cyl_mv[..., :2].abs().flatten(1).amax(1) > 0)
    assert moving.any()
    assert not (moving & (split_legs(st).any(1) | hairpin_legs(st).any(1))).any()   # no element on a moving course
    assert (split_legs(st).any(1) | hairpin_legs(st).any(1))[~moving].any()


def test_old_sampler_gate_cap():
    cfg = TrackCfg(gen=1, max_gates=20, old_share=1.0, old_max_gates=8)
    n = Track(8, "cpu", cfg, seed=6).sample(torch.ones(64)).n_gates
    assert n.max() <= 8 and n.min() >= 3
