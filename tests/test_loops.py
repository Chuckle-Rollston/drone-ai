"""Power loops: a gate listed twice in a row. Rules (course.py POWER LOOP), per-visit numbering, generator and feasibility.
Paths are built by hand (straight lines and circles), expected outcomes from hand geometry."""
import math

import pytest
import torch

from dronerl.course import Reason
from dronerl.track import Track, TrackCfg, TrackState, loop_legs

A, B = (10.0, 0.0, 2.5), (25.0, 0.0, 2.5)


def _layout(gates=(A, A, B)):
    G = len(gates)
    z = lambda *s: torch.zeros(1, *s)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=z(G), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2,
                      cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3), box_half=z(G, 3) + 0.3,
                      box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, 2.5]]),
                      start_yaw=z(), n_gates=torch.tensor([G]), gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))


def _line(a, b, step=0.1):
    a, b = torch.tensor(a), torch.tensor(b)
    n = max(2, int((b - a).norm() / step) + 1)
    return a + (b - a) * torch.linspace(0, 1, n)[:, None]


def _circle(c, r, phi0, phi1, plane="xz", step=0.1):
    n = max(2, int(abs(phi1 - phi0) * r / step) + 1)
    phi = torch.linspace(phi0, phi1, n)
    u, v = r * phi.cos(), r * phi.sin()
    c = torch.tensor(c)
    if plane == "xz":
        return torch.stack((c[0] + u, c[1] + 0 * u, c[2] + v), 1)
    return torch.stack((c[0] + u, c[1] + v, c[2] + 0 * u), 1)


def _fly(pts, gates=(A, A, B)):
    """Walk the course's check along pts (one step per segment); returns (gates passed, first failure reason or 0)."""
    t = Track(1, "cpu", TrackCfg(layout=_layout(gates), bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8)))
    assert t.loops == (gates[0] == gates[1])
    ng = torch.zeros(1, dtype=torch.long)
    for i in range(len(pts) - 1):
        out = t.check(pts[i:i + 2][None], ng)
        if bool(out["crashed"] | out["missed"]):
            return int(ng), int(out["reason"])
        ng = ng + out["passed"].long()
    return int(ng), 0


R = 2.2   # loop radius: the top (2.5 + 4.4 = 6.9 m) stays under the 8 m ceiling


def _power_loop():
    """Through A at x = 10, on to x = 10.5, a vertical circle of radius R (centre above), so it crosses A's plane backwards at
    the top (z = 2.5 + R + R sin(acos(-0.5 / R)) = 6.84 m, above the frame) and forwards near the centre (z = 2.56 m)."""
    p1 = _line((5.0, 0.0, 2.5), (10.5, 0.0, 2.5))
    loop = _circle((10.5, 0.0, 2.5 + R), R, -math.pi / 2, 1.5 * math.pi)
    return torch.cat((p1, loop[1:]))


def test_second_pass_of_the_same_gate_counts():
    pts = torch.cat((_power_loop(), _line((10.5, 0.0, 2.5), (26.0, 0.0, 2.5))[1:]))
    assert _fly(pts) == (3, 0)


def test_loop_counts_once_per_crossing():
    assert _fly(_power_loop()) == (2, 0)          # first pass, then the second pass at the bottom of the circle


def test_straight_on_without_loop_is_a_miss():
    # past A without looping: "behind" A's second visit beyond loop_overshoot (12 m) is a miss
    assert _fly(_line((5.0, 0.0, 2.5), (24.0, 0.0, 2.5))) == (1, Reason.MISSED_GATE)


def test_turn_round_the_side_is_a_miss():
    # a flat U-turn of radius R round the side crosses A's plane backwards at y = 2R-ish, z = 2.5 (below the frame's top)
    p1 = _line((5.0, 0.0, 2.5), (10.5, 0.0, 2.5))
    turn = _circle((10.5, R, 2.5), R, -math.pi / 2, math.pi / 2 + 0.6, plane="xy")
    assert _fly(torch.cat((p1, turn[1:]))) == (1, Reason.MISSED_GATE)


def test_backwards_through_the_gate_is_backwards():
    pts = torch.cat((_line((5.0, 0.0, 2.5), (11.0, 0.0, 2.5)), _line((11.0, 0.0, 2.5), (8.0, 0.0, 2.5))[1:]))
    assert _fly(pts) == (1, Reason.BACKWARDS)


def test_without_a_repeat_the_old_rules_hold():
    # A then B (no repeat): flying on past A towards B is fine, a loop at A is not needed
    assert _fly(_line((5.0, 0.0, 2.5), (26.0, 0.0, 2.5)), gates=(A, B, (40.0, 0.0, 2.5))) == (2, 0)


def test_numbering_follows_the_visit():
    from dronerl.student import gate_ids, gate_numbers
    st = _layout((A, A, B, (40.0, 0.0, 2.5)))
    ids = gate_ids(st)
    assert ids.tolist() == [[0, 0, 2, 3]]
    want = {0: [1, 1, 3, 4], 1: [2, 2, 3, 4], 2: [2, 2, 3, 4], 4: [2, 2, 3, 4]}
    for ng, w in want.items():
        assert gate_numbers(st, ids, torch.tensor([ng])).tolist() == [[float(x) for x in w]]
    # no repeats: slot + 1, as before
    st2 = _layout((A, B, (40.0, 0.0, 2.5)))
    assert gate_numbers(st2, gate_ids(st2), torch.tensor([1])).tolist() == [[1.0, 2.0, 3.0]]


def test_loop_feasibility_by_hand():
    from dronerl.coursegen import loop_radius, loop_rate_ok, loop_top_z
    cfg = TrackCfg()
    # 8 m/s at thrust-to-weight 4: r = 64 / (3 * 9.81) = 2.1747 m, pitch rate 8 / 2.1747 = 3.68 rad/s
    assert loop_radius(cfg) == pytest.approx(2.1747, abs=1e-4)
    assert loop_rate_ok(cfg)
    assert loop_top_z(cfg) == pytest.approx(8.0 - 0.5 - 2 * 2.1747, abs=1e-4)
    # the rate v / r = (tw - 1) g / v: 2 m/s at thrust-to-weight 4 needs 29.43 / 2 = 14.7 rad/s > 12
    assert not loop_rate_ok(TrackCfg(loop_speed=2.0, loop_tw=4.0))
    assert loop_rate_ok(TrackCfg(loop_speed=2.5, loop_tw=4.0))                # 11.8 rad/s


@pytest.fixture(scope="module")
def loop_bank():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=8, loop_share=1.0)
    t = Track(48, "cpu", cfg, seed=5)
    return t, t.sample(torch.ones(48))


def test_generator_loops(loop_bank):
    from dronerl.coursegen import loop_radius, loop_top_z
    from dronerl.track import per_leg
    t, st = loop_bank
    ll = loop_legs(st)
    n = st.n_gates
    has = ll.any(1)
    assert bool((ll.sum(1) <= 1).all())
    assert bool((has | (n == 8)).all()) and bool(has.float().mean() > 0.5)    # every course with a spare column got its loop
    k = ll.float().argmax(1)
    for i in torch.nonzero(has)[:, 0].tolist():
        j = int(k[i])
        assert 2 <= j <= int(n[i]) - 2                                       # the looped gate (j - 1) is neither first nor finish
        g = st.gate_pos[i, j]
        assert float(g[2]) <= loop_top_z(t.cfg) + 1e-5
        assert float(st.gate_pitch[i, j]) == 0 and float(st.gate_roll[i, j]) == 0
        C, B = per_leg(st)
        assert not bool(st.cyl_on[i, C * j:C * j + C].any()) and not bool(st.box_on[i, B * j:B * j + B].any())
        # nothing within 1 m of the loop's footprint (plan view, |x| <= r + 1 along the gate's heading, |y| <= 1.5)
        r = max(loop_radius(t.cfg), (8.0 - 0.5 - float(g[2])) / 2)
        y = float(st.gate_yaw[i, j])
        for xy, rad, on in ((st.cyl_xy[i], st.cyl_r[i], st.cyl_on[i]), (st.box_pos[i, :, :2], st.box_half[i, :, :2].norm(dim=-1), st.box_on[i])):
            rel = xy - g[:2]
            ax = rel[:, 0] * math.cos(y) + rel[:, 1] * math.sin(y)
            ay = rel[:, 1] * math.cos(y) - rel[:, 0] * math.sin(y)
            d = torch.sqrt(torch.relu(ax.abs() - (r + 1)) ** 2 + torch.relu(ay.abs() - 1.5) ** 2)
            assert bool(((d >= rad + 1.0 - 1e-4) | ~on).all())
    assert bool((st.gate_last.argmax(1) == n - 1).all())


def test_loop_shaping_target():
    """EnvCfg.loop_shape: on the loop leg the target is the loop's top, r = (8 - 0.5 - 2.5) / 2 = 2.5 m, so (10, 0, 7.5), until the
    drone is 1.5 r = 3.75 m above the gate (z > 6.25); then the gate again, also when it comes back down."""
    from dronerl.env import EnvCfg, RaceEnv
    cfg = TrackCfg(layout=_layout((A, A, B, (40.0, 0.0, 2.5))), bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8))
    env = RaceEnv(1, "cpu", EnvCfg(loop_shape=True), cfg, seed=0)
    gate = torch.tensor([A])
    env.next_gate = torch.tensor([1])
    for z, want in ((3.0, (10.0, 0.0, 7.5)), (6.0, (10.0, 0.0, 7.5)), (6.5, A), (3.0, A)):
        env.sim.pos = torch.tensor([[11.0, 0.0, z]])
        assert env._loop_target(gate).tolist() == [list(want)], z
    env.next_gate = torch.tensor([2])                     # the next leg is no loop: the target is the gate given, flag cleared
    assert env._loop_target(torch.tensor([B])).tolist() == [list(B)] and not bool(env.loop_up)


def test_loop_starts():
    """EnvCfg.loop_start = 1: every reset starts 0.6 m past the looped gate A (x = 10.6), along its heading, next gate = visit 2."""
    from dronerl.env import EnvCfg, RaceEnv
    cfg = TrackCfg(layout=_layout((A, A, B, (40.0, 0.0, 2.5))), bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8))
    env = RaceEnv(4, "cpu", EnvCfg(loop_start=1.0, loop_start_speed=(8.0, 8.0)), cfg, seed=0)
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    assert env.next_gate.tolist() == [1] * 4
    p = env.sim.pos
    assert torch.allclose(p, torch.tensor([[10.6, 0.0, 2.5]]).expand(4, -1), atol=1e-5)
    assert bool((env.sim.vel[:, 0] > 6.5).all())         # 8 m/s forward plus the usual small reset jitter (<= 0.5 m/s per axis)
