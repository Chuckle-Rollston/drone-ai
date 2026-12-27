"""Three-gate power loop (owner's definition): gate x, gate x+1 above x and half the sideways spacing over, facing the other way
(flown backwards at the top of the loop), gate x+2 beside x. Paths are hand-built corkscrews (a vertical circle whose plane slides
sideways); expected outcomes from hand geometry."""
import math

import pytest
import torch

from dronerl.course import Reason
from dronerl.track import Track, TrackCfg, TrackState, pl3_legs

Z = 2.5


def _layout(h, a, side):
    """Start at x = 0; gate x at (10, 0, Z); x+1 at (10, side a/2, Z + h) facing -x; x+2 at (10, side a, Z); finish at (25, side a, Z)."""
    y = side * a
    gates = [(10.0, 0.0, Z), (10.0, y / 2, Z + h), (10.0, y, Z), (25.0, y, Z)]
    yaws = [0.0, math.pi, 0.0, 0.0]
    G = len(gates)
    z = lambda *s: torch.zeros(1, *s)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=torch.tensor([yaws]), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2,
                      cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3), box_half=z(G, 3) + 0.3,
                      box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, Z]]),
                      start_yaw=z(), n_gates=torch.tensor([G]), gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))


def _track(st):
    return Track(1, "cpu", TrackCfg(layout=st, bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8)))


def _fly(st, pts, ng0=0):
    """Walk the course's check along pts; returns (gates passed, first failure reason or 0)."""
    t = _track(st)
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


def _corkscrew(h, y0, y1, xc=10.3, turns=1.0, step=0.03):
    """Vertical circle of diameter h, bottom at (xc, y0, Z), centre (xc, ., Z + h/2), from the bottom round once (+x at the
    bottom, -x at the top) while y slides linearly from y0 to y1."""
    R = h / 2
    n = int(2 * math.pi * turns * R / step) + 2
    th = torch.linspace(-math.pi / 2, -math.pi / 2 + 2 * math.pi * turns, n)
    f = (th - th[0]) / (2 * math.pi * turns)
    return torch.stack((xc + R * th.cos(), y0 + (y1 - y0) * f, Z + R + R * th.sin()), 1)


CASES = [(1.92, 1.92, 1), (1.92, 1.92, -1), (4.0, 2.5, 1), (2.5, 5.0, -1), (5.0, 3.0, 1)]


@pytest.mark.parametrize("h,a,side", CASES)
def test_corkscrew_passes_all_three(h, a, side):
    # The circle crosses x = 10 at cos(th) = -0.3 / R: on the way over the top at height Z + R + R sqrt(1 - (0.3/R)^2), within
    # 0.07 m of x+1's centre (Z + h) for R >= 0.86, and sideways y = side a (0.5 + ~0.05), within 0.3 m of x+1's side a / 2;
    # coming down likewise within 0.07 m and 0.3 m of x+2. The opening leaves 0.76 - 0.17 = 0.59 m: all four gates pass.
    y = side * a
    pts = torch.cat((_line((4.0, 0.0, Z), (10.3, 0.0, Z)), _corkscrew(h, 0.0, y)[1:], _line((10.3, y, Z), (27.0, y, Z))[1:]))
    assert _fly(_layout(h, a, side), pts) == (4, 0)


def test_upper_gate_counts_only_backwards():
    """x+1 faces -x: flown -x through its opening it passes; flown +x through it is BACKWARDS (next gate x+1, x already passed)."""
    st = _layout(3.0, 3.0, 1)
    zt = Z + 3.0
    assert _fly(st, _line((12.0, 1.5, zt), (8.0, 1.5, zt)), ng0=1) == (2, 0)
    assert _fly(st, _line((8.0, 1.5, zt), (12.0, 1.5, zt)), ng0=1)[1] == Reason.BACKWARDS


def test_flat_turn_back_through_x_fails():
    """A flat U-turn after x that comes back through x itself (not over the top) is not the loop: it fails on the leg to x+1."""
    st = _layout(3.0, 3.0, 1)
    pts = torch.cat((_line((4.0, 0.0, Z), (11.5, 0.0, Z)), _line((11.5, 0.0, Z), (7.0, 0.0, Z))[1:]))
    ng, reason = _fly(st, pts)
    assert ng == 1 and reason in (Reason.BACKWARDS, Reason.MISSED_GATE)


def test_turn_round_the_side_of_the_upper_gate_is_a_miss():
    """Back across the gates' plane (x = 10) going -x at x+1's height but beside its frame (1.5 m off its side): MISSED_GATE."""
    st = _layout(3.0, 3.0, 1)
    zt = Z + 3.0
    pts = torch.cat((_line((4.0, 0.0, Z), (11.0, 0.0, Z)), _line((11.0, 0.0, Z), (11.0, 3.0, zt))[1:], _line((11.0, 3.0, zt), (8.0, 3.0, zt))[1:]))
    assert _fly(st, pts) == (1, Reason.MISSED_GATE)


def test_skipping_the_top_gate_is_a_miss():
    """Flat after x, sideways at x's height, back across the gates' plane through x+2's opening (going -x, under x+1): that
    crossing is in x+1's pass direction but outside its opening, so x+1 is MISSED_GATE (x+2 never counts before x+1)."""
    st = _layout(3.0, 3.0, 1)
    pts = torch.cat((_line((4.0, 0.0, Z), (11.0, 0.0, Z)), _line((11.0, 0.0, Z), (11.0, 3.0, Z))[1:], _line((11.0, 3.0, Z), (8.0, 3.0, Z))[1:]))
    assert _fly(st, pts) == (1, Reason.MISSED_GATE)


def test_feasibility_by_hand():
    from dronerl.coursegen import pl3_ok, pl3_speed
    # touching frames: h = 1.92, r = 0.96; at thrust-to-weight 4 the bottom allows v^2 <= 3 g r = 28.25, v = 5.32 m/s, pitch rate
    # 5.32 / 0.96 = 5.54 rad/s (limit 12); the top needs v >= sqrt(g r) = 3.07 m/s
    assert pl3_speed(1.92) == pytest.approx(5.315, abs=1e-3)
    assert pl3_ok(1.92) and pl3_ok(5.0)
    # a 0.2 m loop at tw 4 would need sqrt(3 g / 0.1) = 17.2 rad/s > 12
    assert not pl3_ok(0.2)


@pytest.fixture(scope="module")
def bank():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=8, pl3_share=1.0)
    t = Track(64, "cpu", cfg, seed=3)
    return t, t.sample(torch.ones(64))


def test_generator_elements(bank):
    OUTER = 2 * (0.76 + 0.20)                                           # inner half-opening + frame width, both sides
    from dronerl.track import per_leg
    t, st = bank
    cfg = t.cfg
    el = pl3_legs(st)
    has = el.any(1)
    assert bool(has.float().mean() > 0.5)
    assert bool((el.sum(1)[has] == 2).all())
    sides, touch_v, touch_l = set(), 0, 0
    C, B = per_leg(st)
    for i in torch.nonzero(has)[:, 0].tolist():
        k = int(torch.nonzero(el[i])[0, 0]) - 1                          # gate x
        assert 1 <= k and k + 2 <= int(st.n_gates[i]) - 2                 # neither first nor finish
        p0, p1, p2 = st.gate_pos[i, k], st.gate_pos[i, k + 1], st.gate_pos[i, k + 2]
        y0 = float(st.gate_yaw[i, k])
        fwd = torch.tensor([math.cos(y0), math.sin(y0)])
        left = torch.tensor([-math.sin(y0), math.cos(y0)])
        h = float(p1[2] - p0[2])
        lat = float(((p2 - p0)[:2] * left).sum())
        assert abs(float(((p2 - p0)[:2] * fwd).sum())) < 1e-4 and abs(float(((p1 - p0)[:2] * fwd).sum())) < 1e-4
        assert float(((p1 - p0)[:2] * left).sum()) == pytest.approx(lat / 2, abs=1e-4)
        assert float(p2[2]) == pytest.approx(float(p0[2]), abs=1e-5)
        assert cfg.pl3_vert[0] - 1e-4 <= h <= cfg.pl3_vert[1] + 1e-4 and cfg.pl3_lat[0] - 1e-4 <= abs(lat) <= cfg.pl3_lat[1] + 1e-4
        touch_v += abs(h - OUTER) < 1e-4
        touch_l += abs(abs(lat) - OUTER) < 1e-4
        sides.add(lat > 0)
        assert math.cos(float(st.gate_yaw[i, k + 1]) - y0) == pytest.approx(-1.0, abs=1e-5)
        assert math.cos(float(st.gate_yaw[i, k + 2]) - y0) == pytest.approx(1.0, abs=1e-5)
        assert float(p1[2]) + OUTER / 2 <= 8.0 - 0.1 + 1e-4                 # x+1's frame under the ceiling
        for j in (k, k + 1, k + 2):
            assert float(st.gate_pitch[i, j]) == 0 and float(st.gate_roll[i, j]) == 0
        for leg in (k + 1, k + 2):                                       # the two element legs carry no obstacles
            assert not bool(st.cyl_on[i, C * leg:C * leg + C].any()) and not bool(st.box_on[i, B * leg:B * leg + B].any())
    assert sides == {True, False} and touch_v > 0 and touch_l > 0
    assert bool((st.gate_last.argmax(1) == st.n_gates - 1).all())


def test_shaping_waypoint():
    """EnvCfg.pl3_shape: on the leg to x+1 (h = 3, r = 1.5) the target is 1.5 m on x+1's approach side (x+1 faces -x, so at
    x = 11.5) at its height, until the drone comes within 0.75 m of that point; then x+1 itself."""
    from dronerl.env import EnvCfg, RaceEnv
    st = _layout(3.0, 3.0, 1)
    env = RaceEnv(1, "cpu", EnvCfg(pl3_shape=True), TrackCfg(layout=st, bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8)), seed=0)
    g1 = torch.tensor([[10.0, 1.5, Z + 3.0]])
    env.next_gate = torch.tensor([1])
    wp = [11.5, 1.5, Z + 3.0]
    env.sim.pos = torch.tensor([[11.0, 0.0, Z]])
    assert torch.allclose(env._pl3_target(g1), torch.tensor([wp]), atol=1e-5)
    env.sim.pos = torch.tensor([[11.6, 1.4, Z + 2.6]])                   # 0.42 m from the waypoint
    assert torch.allclose(env._pl3_target(g1), g1)
    env.sim.pos = torch.tensor([[11.0, 0.0, Z]])                         # stays switched for the rest of the leg
    assert torch.allclose(env._pl3_target(g1), g1)


def test_touching_frames_are_exactly_adjacent():
    """Touching spacing (TrackCfg defaults, coursegen.pl3_outer) is 2 (0.76 + 0.20) = 1.92 m. Gate x and x+2 side by side then
    share one edge line: a point on it is on both frames (distance 0), and points 1 cm to either side are inside one frame and
    1 cm clear of the other, so the frames neither overlap nor leave a gap. Likewise x and x+1 above (h = 1.92), and spacings
    below 1.92 are raised to it."""
    from dronerl.coursegen import pl3_outer
    assert pl3_outer(TrackCfg()) == pytest.approx(1.92)
    t = _track(_layout(1.92, 1.92, 1))
    d2 = lambda y, z: float(t._ring_dist2(torch.zeros(1), torch.tensor([y]), torch.tensor([z]))[0])
    # in gate x's frame the shared edge is at y = 0.96; in x+2's frame (1.92 to the left) the same line is at y = -0.96
    assert d2(0.96, 0.0) == 0.0 and d2(-0.96, 0.0) == 0.0
    assert d2(0.97, 0.0) == pytest.approx(1e-4, rel=1e-3)     # 1 cm beyond the line: 1 cm clear of x ...
    assert d2(0.97 - 1.92, 0.0) == 0.0                        # ... and the same point in x+2's frame (y = -0.95) is on its bar
    # x+1 above x: edge line z = +0.96 of x is z = -0.96 of x+1 (its y offset 0.96 keeps x's bar inside x+1's width)
    assert d2(0.0, 0.96) == 0.0 and d2(0.0, 0.97) == pytest.approx(1e-4, rel=1e-3)
    cfg = TrackCfg(gen=1, max_gates=8, pl3_share=1.0, pl3_touch=0.0, pl3_vert=(1.0, 1.5), pl3_lat=(1.0, 1.5))
    st = Track(16, "cpu", cfg, seed=4).sample(torch.ones(16))
    el = pl3_legs(st)
    for i in torch.nonzero(el.any(1))[:, 0].tolist():
        k = int(torch.nonzero(el[i])[0, 0]) - 1
        assert float(st.gate_pos[i, k + 1, 2] - st.gate_pos[i, k, 2]) == pytest.approx(1.92, abs=1e-5)
        assert float((st.gate_pos[i, k + 2, :2] - st.gate_pos[i, k, :2]).norm()) == pytest.approx(1.92, abs=1e-5)


def test_numbers_and_flash_follow_the_element():
    """Student camera cues through the element: gates x, x+1, x+2 (columns 0, 1, 2 of _layout) show their own sequence numbers
    1, 2, 3 (distinct gates), and the flashing strip is on the next gate only, moving 0 -> 1 -> 2 -> 3 as they are passed."""
    from dronerl.env import RaceEnv
    from dronerl.student import GateLights, Sensors, gate_ids, gate_numbers
    st = _layout(1.92, 1.92, -1)
    env = RaceEnv(1, "cpu", course_cfg=TrackCfg(layout=st, numbers=True, bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8)), seed=0, auto_reset=False)
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    s = Sensors(env, seed=1, leds=GateLights(p_on=1.0, p_flash=1.0, level=(0.5, 0.5)))
    s.flash_phase = torch.full((1,), math.pi / 2)                       # sin(.) = 1 at t = 0: bright phase
    env.steps = torch.zeros(1, dtype=torch.long)
    ids = gate_ids(env.course.state)
    for ng in range(4):
        env.next_gate = torch.tensor([ng])
        assert gate_numbers(env.course.state, ids, env.next_gate).tolist() == [[1.0, 2.0, 3.0, 4.0]]
        g = s.gate_glow(ids)[0].tolist()
        assert g == [1.0 if j == ng else 0.5 for j in range(4)], (ng, g)


def test_signs_move_beside_stacked_gates():
    """render.sign_sides: a sign is 1.5 m square on top of the frame (outer half 0.96), so with x+1 above x it would stand in
    x+1's frame. Touching (h = 1.92, a = 1.92, left): x+1 is 0.96 to the left of x and 0.96 to the right of x+2, so x's sign goes
    to x's right (-1), x+2's to its left (+1); x+1 and the finish keep theirs on top. Wide (h = 4, a = 5): x+1 is 2.5 m to the
    side, beyond the sign (0.75) plus its frame (0.96): all on top."""
    from dronerl.render import sign_sides
    st = _layout(1.92, 1.92, 1)
    assert sign_sides(st.gate_pos, st.gate_yaw, 0.96).tolist() == [[-1.0, 0.0, 1.0, 0.0]]
    st = _layout(1.92, 1.92, -1)
    assert sign_sides(st.gate_pos, st.gate_yaw, 0.96).tolist() == [[1.0, 0.0, -1.0, 0.0]]
    st = _layout(4.0, 5.0, 1)
    assert sign_sides(st.gate_pos, st.gate_yaw, 0.96).tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_family_preset_always_has_one_element():
    """PRESETS["pl3_family"]: 5-6 gates, every course with exactly one element (pl3_room keeps two gate columns free), both sides."""
    from dronerl.track import PRESETS
    for d in (0.0, 1.0):
        t = Track(128, "cpu", TrackCfg(**PRESETS["pl3_family"]), seed=3)
        t.reset(torch.ones(128, dtype=torch.bool), torch.full((128,), d))
        legs = pl3_legs(t.state)
        assert bool((legs.sum(1) == 2).all())           # x -> x+1 and x+1 -> x+2
        assert int(t.state.n_gates.min()) >= 5 and int(t.state.n_gates.max()) <= 6
        if d == 0.0:
            assert bool((t.state.n_gates == 5).all())    # difficulty 0 draws min_gates = 3, plus the two new gates
