"""Split-S (AGENTS.md 3D stage item 3): gate U, gate L straight below it facing the other way. The drone goes through U, half-rolls
and pulls through a descending half-loop beyond the gates, and comes back through L. Paths are hand-built (line, vertical half
circle, line); expected outcomes from hand geometry."""
import math

import pytest
import torch

from dronerl.course import Reason
from dronerl.track import Track, TrackCfg, TrackState, pl3_legs, split_legs

ZL = 2.0


def _layout(h, lat=0.0):
    """Start at (0, 0, ZL + h); U at (10, 0, ZL + h) facing +x; L at (10, lat, ZL) facing -x; finish at (-2, lat, ZL) facing -x."""
    gates = [(10.0, 0.0, ZL + h), (10.0, lat, ZL), (-2.0, lat, ZL)]
    yaws = [0.0, math.pi, math.pi]
    G = len(gates)
    z = lambda *s: torch.zeros(1, *s)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=torch.tensor([yaws]), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2,
                      cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3), box_half=z(G, 3) + 0.3,
                      box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, ZL + h]]),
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
    a, b = torch.tensor(a), torch.tensor(b)
    n = max(2, int((b - a).norm() / step) + 1)
    return a + (b - a) * torch.linspace(0, 1, n)[:, None]


def _half_loop(h, x0=10.4, y0=0.0, y1=0.0, step=0.03):
    """Vertical half circle of diameter h beyond x0: from the top (x0, y0, ZL + h) heading +x, round the far side, to the bottom
    (x0, y1, ZL) heading -x; y slides linearly from y0 to y1."""
    R = h / 2
    n = int(math.pi * R / step) + 2
    th = torch.linspace(0, math.pi, n)
    return torch.stack((x0 + R * th.sin(), y0 + (y1 - y0) * th / math.pi, ZL + R + R * th.cos()), 1)


@pytest.mark.parametrize("h,lat", [(1.92, 0.0), (1.92, 0.4), (3.0, -0.4), (4.5, 0.0)])
def test_split_s_passes_upper_then_lower_then_finish(h, lat):
    # The line crosses x = 10 at U's centre height going +x; the half circle stays at x >= 10.4 (beyond both frames, whose depth
    # is +-0.05 and whose border is at y = +-0.76..0.96); the return line crosses x = 10 going -x at L's centre height and y = lat,
    # inside L's opening (|lat| <= 0.4 < 0.76 - 0.17); then x = -2 at the finish's centre. All three pass.
    zu = ZL + h
    pts = torch.cat((_line((2.0, 0.0, zu), (10.4, 0.0, zu)), _half_loop(h, y1=lat)[1:], _line((10.4, lat, ZL), (-4.0, lat, ZL))[1:]))
    assert _fly(_layout(h, lat), pts) == (3, 0)


def test_lower_gate_counts_only_flown_back():
    """L faces -x: with U passed, flown -x through L's opening it passes; flown +x through it is BACKWARDS."""
    st = _layout(3.0)
    assert _fly(st, _line((12.0, 0.0, ZL), (8.0, 0.0, ZL)), ng0=1) == (2, 0)
    assert _fly(st, _line((8.0, 0.0, ZL), (12.0, 0.0, ZL)), ng0=1)[1] == Reason.BACKWARDS


def test_upper_gate_flown_back_does_not_count():
    """With U next, crossing U's opening going -x (against its +x pass direction) is BACKWARDS, not a pass."""
    st = _layout(3.0)
    zu = ZL + 3.0
    assert _fly(st, _line((12.0, 0.0, zu), (8.0, 0.0, zu)))[1] == Reason.BACKWARDS


def test_flat_turn_back_through_the_upper_gate_fails():
    """Through U, then a flat U-turn at U's height back through U's own opening (not down to L): the drone crosses the gates'
    plane going -x outside L's opening (1.92 m or more above it), so it fails on the leg to L."""
    st = _layout(3.0)
    zu = ZL + 3.0
    pts = torch.cat((_line((2.0, 0.0, zu), (11.5, 0.0, zu)), _line((11.5, 0.0, zu), (7.0, 0.0, zu))[1:]))
    ng, reason = _fly(st, pts)
    assert ng == 1 and reason in (Reason.BACKWARDS, Reason.MISSED_GATE)


def test_coming_back_beside_the_lower_gate_is_a_miss():
    """Through U, down beyond the gates, then back across the plane going -x at L's height but 1.5 m beside its frame (outer
    edge at 0.96): MISSED_GATE."""
    st = _layout(3.0)
    zu = ZL + 3.0
    pts = torch.cat((_line((2.0, 0.0, zu), (11.0, 0.0, zu)), _line((11.0, 0.0, zu), (11.0, 2.5, ZL))[1:],
                     _line((11.0, 2.5, ZL), (8.0, 2.5, ZL))[1:]))
    assert _fly(st, pts) == (1, Reason.MISSED_GATE)


def test_split_and_pl3_leg_detection():
    st = _layout(1.92)
    assert split_legs(st)[0].tolist() == [False, True, False]
    assert pl3_legs(st)[0].tolist() == [False, True, False]       # the three-gate loop's frame and shaping rules apply
    st2 = _layout(1.92, lat=0.9)                                  # too far to the side for a split-S
    assert not bool(split_legs(st2).any())


def test_feasibility_and_heights_by_hand():
    from dronerl.coursegen import split_heights, split_ok
    cfg = TrackCfg()
    # touching frames: diameter 1.92 m, r = 0.96; at thrust-to-weight 4 the bottom allows v^2 <= 3 g r = 28.25 (5.32 m/s), pitch
    # rate 5.54 rad/s; a 0.2 m half-loop would need 17.2 rad/s > 12
    assert split_ok(1.92) and split_ok(4.5) and not split_ok(0.2)
    # ceiling 8, frame half-height 0.96, margin 0.1: L's centre at most 8 - 0.1 - 0.96 - h; floor 1.2
    zl, zu, ok = split_heights(torch.tensor([3.0, 3.0, 9.0]), torch.tensor([1.92, 4.5, 4.5]), cfg)
    assert zl.tolist() == pytest.approx([3.0 - 0.96, 1.2, 8 - 0.1 - 0.96 - 4.5], abs=1e-5)   # middle kept; floor; ceiling
    assert (zu - zl).tolist() == pytest.approx([1.92, 4.5, 4.5], abs=1e-5)
    assert bool(ok.all())
    assert not bool(split_heights(torch.tensor([3.0]), torch.tensor([5.8]), cfg)[2].all())        # 7.9 - 0.96 - 5.8 < 1.2


@pytest.fixture(scope="module")
def bank():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=8, split_share=1.0, tilt_share=0.5)
    t = Track(96, "cpu", cfg, seed=4)
    return cfg, t.sample(torch.ones(96))


def test_generator_elements(bank):
    cfg, st = bank
    e = split_legs(st)
    assert e.any(1).float().mean() > 0.6
    for i in range(st.gate_pos.shape[0]):
        if not bool(e[i].any()):
            continue
        assert int(e[i].sum()) == 1
        L = int(e[i].nonzero()[0, 0])
        U = L - 1
        pu, pl = st.gate_pos[i, U], st.gate_pos[i, L]
        h = float(pu[2] - pl[2])
        assert 1.92 - 1e-4 <= h <= cfg.split_vert[1] + 1e-4
        assert float((pu[:2] - pl[:2]).norm()) <= cfg.split_lat + 1e-4
        assert float(pl[2]) >= cfg.split_floor - 1e-4 and float(pu[2]) + 0.96 <= 8.0 - 0.1 + 1e-4
        assert math.cos(float(st.gate_yaw[i, U] - st.gate_yaw[i, L])) < -0.866
        assert float(st.gate_pitch[i, U].abs() + st.gate_pitch[i, L].abs() + st.gate_roll[i, U].abs() + st.gate_roll[i, L].abs()) == 0
        assert U >= 1 and float((st.gate_pos[i, U, :2] - st.gate_pos[i, U - 1, :2]).norm()) >= cfg.split_lead - 1e-4
        n = int(st.n_gates[i])
        if L + 1 < n:                       # the exit leaves 25-65 degrees off straight back (measured from U's position)
            back = float(st.gate_yaw[i, U]) + math.pi
            v = st.gate_pos[i, L + 1, :2] - st.gate_pos[i, U, :2]
            off = abs(math.degrees(math.remainder(math.atan2(float(v[1]), float(v[0])) - back, 2 * math.pi)))
            assert 25 - 1e-3 <= off <= 65 + 1e-3
        # no other gate near the half-loop (beyond the gates, h / 2 out along U's heading)
        y = float(st.gate_yaw[i, U])
        c = pu[:2] + (h / 2) * torch.tensor([math.cos(y), math.sin(y)])
        for j in range(n):
            if j not in (U, L):
                assert float((st.gate_pos[i, j, :2] - c).norm()) >= h / 2 + 3.0 - 1e-4


def test_default_draws_nothing_and_splits_need_room():
    """split_share 0 leaves add_split out entirely (golden fingerprints in test_tilt cover bit-identity); a course with no spare
    gate column gets no split-S."""
    t = Track(16, "cpu", TrackCfg(gen=1, fixed_gates=5, max_gates=5, split_share=1.0), seed=1)
    st = t.sample(torch.ones(16))
    assert not bool(split_legs(st).any())


def test_numbers_and_signs_for_the_stacked_pair():
    from dronerl.render import sign_sides
    from dronerl.student import gate_numbers
    st = _layout(1.92)
    side = sign_sides(st.gate_pos, st.gate_yaw, 0.96)
    assert int(side[0, 1]) != 0                                    # L has U right above it: its sign moves beside the frame
    nums = gate_numbers(st, torch.arange(3)[None])
    assert nums[0].tolist() == [1, 2, 3]                           # one visit each: U is 1, L is 2


def test_a_flipped_next_gate_pair_is_not_an_element_leg():
    """Two consecutive gates side by side facing opposite ways are a three-gate-loop leg by geometry; if they are a crossover pair
    (gate k's mate is gate k-1, companions.py) they are not an element leg, so the loop frame and shaping stay off."""
    st = _layout(1.92)
    assert pl3_legs(st)[0].tolist() == [False, True, False] and split_legs(st)[0].tolist() == [False, True, False]
    st.mate = torch.tensor([[1, 0, -1]])
    assert not bool(pl3_legs(st).any()) and not bool(split_legs(st).any())


def test_no_companions_on_courses_with_an_element():
    cfg = TrackCfg(gen=1, max_gates=8, split_share=1.0, pair_p=1.0, decoy_p=1.0)
    t = Track(24, "cpu", cfg, seed=2)
    st = t.sample(torch.ones(24))
    el = pl3_legs(st).any(1)
    assert bool(el.any()) and bool((~el).any())
    assert bool((st.mate[el] < 0).all())                          # element courses keep no partner or decoy
