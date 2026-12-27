"""Dive (owner's sketch, 23 Dec 2026; coursegen.add_dive): gate 1 upright, gates 2-4 flat and stacked on one vertical line (flown
straight down), gate 2's near edge against gate 1's bottom bar, gate 5 upright again, hanging from gate 4's far edge, flown forward.
Paths are hand-built (lines and quarter circles); expected outcomes and geometry come from hand numbers: gate half opening 0.76,
frame 0.20 wide and 0.10 deep (outer half width 0.96), drone sphere 0.17, so a pass needs the centre within 0.59 of the opening's
centre on both axes; joint height 0.76 + 0.10 = 0.86, flat-gate offset 0.05 + 0.96 = 1.01."""
import math

import pytest
import torch

from dronerl.course import Reason
from dronerl.track import Track, TrackCfg, TrackState, dive_gates, dive_legs, flat_gates, loop_legs, pl3_legs, split_legs

Z1 = 6.9           # gate 1 centre height (frame top 7.86 under the 8 m ceiling; h = 2 leaves gate 5 at 2.0 m)
X1 = 10.0          # gate 1 plane (x)
J, S = 0.86, 1.01  # by hand: bar centre line below gate 1's centre; flat gate centre beyond gate 1's plane


def _layout(h, yaw=0.0):
    """Start (0, 0, Z1); gate 1 at (X1, 0, Z1) facing +x; flat gates 2-4 at x = X1 + 1.01, z = Z1 - 0.86 - (0, h, 2h); gate 5 at
    x = X1 + 2.02, z = Z1 - 1.72 - 2h, facing +x; finish 12 m further at gate 5's height. yaw turns the whole layout about the start."""
    z4 = Z1 - J - 2 * h
    pts = [(X1, 0.0, Z1), (X1 + S, 0.0, Z1 - J), (X1 + S, 0.0, Z1 - J - h), (X1 + S, 0.0, z4), (X1 + 2 * S, 0.0, z4 - J),
           (X1 + 2 * S + 12.0, 0.0, z4 - J)]
    c, s = math.cos(yaw), math.sin(yaw)
    gates = [(x * c - y * s, x * s + y * c, z) for x, y, z in pts]
    G = len(gates)
    z = lambda *sh: torch.zeros(1, *sh)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=torch.full((1, G), yaw),
                      gate_pitch=torch.tensor([[0.0, -math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0, 0.0]]), gate_roll=z(G),
                      cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool),
                      box_pos=z(G, 3), box_half=z(G, 3) + 0.3, box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool),
                      start_pos=torch.tensor([[0.0, 0.0, Z1]]), start_yaw=z() + yaw, n_gates=torch.tensor([G]),
                      gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))


def _fly(st, pts, ng0=0):
    """Walk the course's check along pts; returns (gates passed, first failure reason or 0)."""
    t = Track(1, "cpu", TrackCfg(layout=st))
    assert t.tilted and t.dive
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


def _arc(cx, cz, r, th0, th1, step=0.03):
    """Circle in the x-z plane (y = 0) about (cx, cz), angle th measured from +x towards +z."""
    n = int(abs(th1 - th0) * r / step) + 2
    th = torch.linspace(th0, th1, n)
    return torch.stack((cx + r * th.cos(), torch.zeros(n), cz + r * th.sin()), 1)


@pytest.mark.parametrize("h", [0.6, 1.0, 2.0])
def test_dive_through_touching_frames_passes_every_gate(h):
    """Level through gate 1 at Z1 - 0.3 (inside: 0.3 < 0.59); a quarter circle of radius 0.5 about (X1 + 0.21, Z1 - 0.8) turns it
    straight down at x = X1 + 0.71, 0.30 before the flat gates' centre line (inside); it stays >= 0.46 m from the joint (gate 1's
    bottom bar, x X1 +- 0.05, z down to Z1 - 0.76; gate 2's near bar, x X1 + 0.05 .. X1 + 0.25, z Z1 - 0.86 +- 0.05). Down through
    gates 2, 3 and 4; 0.3 below gate 4 a quarter circle of radius 0.6 about (X1 + 1.31, z4 - 0.3) turns it level at z4 - 0.9, 0.04 under
    gate 5's centre (z4 - 0.86), through gate 5 (plane X1 + 2.02) and the finish. Touching frames are not crashes: 6 gates, no failure."""
    z4 = Z1 - J - 2 * h
    pts = torch.cat((_line((2.0, 0.0, Z1 - 0.3), (X1 + 0.21, 0.0, Z1 - 0.3)),
                     _arc(X1 + 0.21, Z1 - 0.8, 0.5, math.pi / 2, 0.0)[1:],
                     _line((X1 + 0.71, 0.0, Z1 - 0.8), (X1 + 0.71, 0.0, z4 - 0.3))[1:],
                     _arc(X1 + 1.31, z4 - 0.3, 0.6, math.pi, 1.5 * math.pi)[1:],
                     _line((X1 + 1.31, 0.0, z4 - 0.9), (X1 + 2.02 + 14.0, 0.0, z4 - 0.9))[1:]))
    assert _fly(_layout(h), pts) == (6, 0)


def test_dive_in_a_yawed_layout_passes():
    """The same path turned by 35 degrees with the layout: same result (the flat gates' frame follows the yaw)."""
    h, yaw = 1.0, math.radians(35.0)
    z4 = Z1 - J - 2 * h
    pts = torch.cat((_line((2.0, 0.0, Z1 - 0.3), (X1 + 0.21, 0.0, Z1 - 0.3)), _arc(X1 + 0.21, Z1 - 0.8, 0.5, math.pi / 2, 0.0)[1:],
                     _line((X1 + 0.71, 0.0, Z1 - 0.8), (X1 + 0.71, 0.0, z4 - 0.3))[1:],
                     _arc(X1 + 1.31, z4 - 0.3, 0.6, math.pi, 1.5 * math.pi)[1:],
                     _line((X1 + 1.31, 0.0, z4 - 0.9), (X1 + 16.0, 0.0, z4 - 0.9))[1:]))
    c, s = math.cos(yaw), math.sin(yaw)
    pts = torch.stack((pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c, pts[:, 2]), 1)
    assert _fly(_layout(h, yaw), pts) == (6, 0)


def test_flat_gate_flown_upwards_is_backwards():
    """With gate 2 next (gate 1 passed), climbing up through gate 2's opening (between gates 2 and 3, h = 1) is BACKWARDS."""
    st = _layout(1.0)
    assert _fly(st, _line((X1 + S, 0.0, Z1 - J - 0.5), (X1 + S, 0.0, Z1 - 0.3)), ng0=1) == (1, Reason.BACKWARDS)


def test_flat_gate_flown_down_beside_it_is_a_miss():
    """Down across gate 2's plane 1.5 m to its side (outer edge 0.96: clear of the frame by 0.54 - 0.17), within 3 m: MISSED_GATE."""
    st = _layout(1.0)
    assert _fly(st, _line((X1 + S, 1.5, Z1 - 0.3), (X1 + S, 1.5, Z1 - 1.3)), ng0=1) == (1, Reason.MISSED_GATE)


@pytest.mark.parametrize("off,expect", [(-0.55, (2, 0)), (0.55, (2, 0)), (-0.64, (1, Reason.HIT_GATE)), (0.64, (1, Reason.HIT_GATE))])
def test_flat_gate_edge(off, expect):
    """Straight down through gate 2 at off metres along the heading from its centre. |off| = 0.55: the sphere's edge is 0.04 inside
    the opening (0.76 - 0.55 = 0.21 > 0.17): a pass. |off| = 0.64: the bar's inner face is 0.12 away (< 0.17): the frame is hit, and
    the crossing (0.64 > 0.59) would not have been a pass anyway. (The path ends between gates 2 and 3.)"""
    st = _layout(1.0)
    assert _fly(st, _line((X1 + S + off, 0.0, Z1 - 0.3), (X1 + S + off, 0.0, Z1 - 1.4)), ng0=1) == expect


def test_cutting_the_joint_hits_a_frame():
    """Through gate 1 at Z1 - 0.55 (inside), then straight down at x = X1 + 0.15, the middle of gate 2's near bar (and 0.10 from gate
    1's frame face): HIT_GATE with one gate passed."""
    st = _layout(1.0)
    pts = torch.cat((_line((2.0, 0.0, Z1 - 0.55), (X1 + 0.15, 0.0, Z1 - 0.55)), _line((X1 + 0.15, 0.0, Z1 - 0.55), (X1 + 0.15, 0.0, Z1 - 1.5))[1:]))
    assert _fly(st, pts) == (1, Reason.HIT_GATE)


def test_falling_past_gate_3_after_gate_2_is_a_miss():
    """Through gate 2, then sideways off the stack and down past gate 3's plane 1.5 m beside it: MISSED_GATE with 2 gates passed."""
    st = _layout(1.0)
    z2 = Z1 - J
    pts = torch.cat((_line((X1 + S, 0.0, z2 + 0.4), (X1 + S, 0.0, z2 - 0.4)), _line((X1 + S, 0.0, z2 - 0.4), (X1 + S, 1.5, z2 - 0.5))[1:],
                     _line((X1 + S, 1.5, z2 - 0.5), (X1 + S, 1.5, z2 - 1.6))[1:]))
    assert _fly(st, pts, ng0=1) == (2, Reason.MISSED_GATE)


def test_leg_and_gate_detection():
    st = _layout(0.6)
    assert flat_gates(st)[0].tolist() == [False, True, True, True, False, False]
    assert dive_legs(st)[0].tolist() == [False, True, True, True, True, False]
    assert dive_gates(st)[0].tolist() == [True, True, True, True, True, False]
    assert not bool(pl3_legs(st).any() | split_legs(st).any() | loop_legs(st).any())


def test_frame_takes_the_heading_inside_the_dive():
    """Track.frame on the dive legs: heading = the layout's yaw (35 deg), origin 8 m before the next gate along it."""
    yaw = math.radians(35.0)
    st = _layout(1.0, yaw)
    t = Track(1, "cpu", TrackCfg(layout=st))
    for ng in (1, 2, 3, 4):
        org, th = t.frame(torch.tensor([ng]))
        assert float(th) == pytest.approx(yaw, abs=1e-5)
        gate = st.gate_pos[0, ng, :2]
        assert (org[0] - (gate - 8 * torch.tensor([math.cos(yaw), math.sin(yaw)]))).abs().max() < 1e-4


def test_heights_and_speed_by_hand():
    from dronerl.coursegen import dive_heights, dive_joint, dive_speed, dive_step
    cfg = TrackCfg()
    assert dive_joint(cfg) == pytest.approx(0.86) and dive_step(cfg) == pytest.approx(1.01)
    # span 2 * 0.86 + 2 h; middle kept at z; floor 1.2 for gate 5; gate 1 centre at most 8 - 0.1 - 0.96 = 6.94
    z1, z5, ok = dive_heights(torch.tensor([3.5, 2.0, 6.0]), torch.tensor([1.0, 2.0, 0.6]), cfg)
    assert z1.tolist() == pytest.approx([3.5 + 1.86, 1.2 + 5.72, 6.94], abs=1e-5)
    assert z5.tolist() == pytest.approx([3.5 - 1.86, 1.2, 6.94 - 2.92], abs=1e-5)
    assert bool(ok.all())
    assert not bool(dive_heights(torch.tensor([3.0]), torch.tensor([2.05]), cfg)[2].any())      # 1.2 + 5.82 > 6.94
    assert dive_speed(0.86) == pytest.approx(math.sqrt(3 * 9.81 * 0.86))                       # 5.03 m/s at thrust-to-weight 4


@pytest.fixture(scope="module")
def dive_bank():
    cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, dive_share=1.0, tilt_share=1.0, tilt_gates=1.0)
    t = Track(96, "cpu", cfg, seed=5)
    t.reset(torch.ones(96, dtype=torch.bool), torch.ones(96))
    return t.state


def test_generator_geometry(dive_bank):
    st = dive_bank
    d = dive_legs(st)
    has = d.any(1)
    assert int(has.sum()) >= 30
    for i in torch.nonzero(has)[:, 0].tolist():
        j = int(d[i].float().argmax()) - 1                                       # gate 1's column
        assert d[i].sum() == 4 and d[i, j + 1:j + 5].all()
        P, yaw = st.gate_pos[i, j:j + 5], float(st.gate_yaw[i, j])
        f = torch.tensor([math.cos(yaw), math.sin(yaw)])
        assert (st.gate_yaw[i, j:j + 5] - yaw).abs().max() < 1e-6
        assert st.gate_pitch[i, j:j + 5].tolist() == pytest.approx([0.0, -math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0], abs=1e-6)
        assert st.gate_roll[i, j:j + 5].abs().max() < 1e-6                         # tilt (on every gate here) skipped them
        for m, along in ((1, 1.01), (2, 1.01), (3, 1.01), (4, 2.02)):
            assert (P[m, :2] - P[0, :2] - along * f).abs().max() < 1e-4
        h = float(P[1, 2] - P[2, 2])
        assert 0.6 - 1e-4 <= h <= 2.0 + 1e-4
        assert [float(P[0, 2] - P[m, 2]) for m in (1, 2, 3, 4)] == pytest.approx([0.86, 0.86 + h, 0.86 + 2 * h, 1.72 + 2 * h], abs=1e-4)
        assert float(P[4, 2]) >= 1.2 - 1e-4 and float(P[0, 2]) + 0.96 <= 7.9 + 1e-4
        # no switched-on obstacle within 1.5 m (plan, bounding circle) of the line gate 1 -> gate 5
        def to_line(q):
            t = ((q - P[0, :2]) @ f).clamp(0, 2.02)
            return (q - P[0, :2] - t[:, None] * f).norm(dim=-1)
        xy = torch.cat((st.cyl_xy[i], st.box_pos[i, :, :2]))
        R = torch.cat((st.cyl_r[i], st.box_half[i, :, :2].norm(dim=-1)))
        on = torch.cat((st.cyl_on[i], st.box_on[i]))
        assert bool(((to_line(xy) - R >= 1.5) | ~on).all())
        others = torch.ones(st.gate_pos.shape[1], dtype=torch.bool)
        others[j:j + 5] = False
        others[int(st.n_gates[i]):] = False
        assert bool((to_line(st.gate_pos[i, :, :2])[others] >= 3.0 - 1e-4).all())
    assert not bool((pl3_legs(st) | split_legs(st) | loop_legs(st))[has].any())


def test_dive_share_zero_draws_nothing():
    """dive_share 0 (the default): no flat gates; the same seed gives the same courses with the field unset or set to 0."""
    kw = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, split_share=0.5)
    a = Track(16, "cpu", TrackCfg(**kw), seed=3).state
    b = Track(16, "cpu", TrackCfg(**kw, dive_share=0.0), seed=3).state
    assert not bool(flat_gates(a).any())
    for k, v in vars(a).items():
        assert torch.equal(v, getattr(b, k)), k


def test_dive_shape_waypoint():
    """EnvCfg.dive_shape: on the leg to gate 2 the target is first 0.6 m above gate 2's centre (min(0.6, |gate 1 -> gate 2| / 2 =
    0.664)); once the drone is within 0.4 m of that point the target is gate 2 for the rest of the leg."""
    from dronerl.env import EnvCfg, RaceEnv
    st = _layout(1.0)
    env = RaceEnv(1, "cpu", EnvCfg(dive_shape=True), TrackCfg(layout=st), auto_reset=False)
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    env.next_gate = torch.tensor([1])
    g2 = st.gate_pos[:, 1]
    wp = torch.tensor([[X1 + S, 0.0, Z1 - J + 0.6]])
    assert torch.allclose(env._dive_target(g2), wp, atol=1e-5)
    env.sim.pos = wp + torch.tensor([[0.0, 0.3, 0.0]])
    assert torch.allclose(env._dive_target(g2), g2, atol=1e-6)
    env.sim.pos = torch.tensor([[X1, 0.0, Z1]])
    assert torch.allclose(env._dive_target(g2), g2, atol=1e-6)
    env.next_gate = torch.tensor([2])                                            # next leg: its own waypoint, 0.5 m above gate 3
    g3 = st.gate_pos[:, 2]
    assert torch.allclose(env._dive_target(g3), g3 + torch.tensor([[0.0, 0.0, 0.5]]), atol=1e-5)


def test_scripted_pilot_flies_the_tightest_dive():
    """Feasibility: the scripted pilot (dronerl.pilot.DivePilot, no learning) flies a dive of the tightest spacing at nominal physics
    through every gate, within the thrust available and the rate limit (12 rad/s)."""
    from dronerl.evaluate import evaluate
    from dronerl.pilot import DivePilot
    st = _layout(0.6)
    pilot = DivePilot(v_max=8.0)
    r, tr, env, ok, lap = evaluate(pilot, 1, 0.0, "cpu", 0, course_cfg=TrackCfg(layout=st), record=True)
    assert bool(ok[0]), r["fail_reasons"]
    assert float(pilot.peak[0, 0]) < 4.0
    assert float((tr["omega"][:, 0].norm(dim=-1) * tr["live"][:, 0]).max()) < 12.0


def test_video_frames_draw_flat_gates_flat():
    """Regression (23 Dec 2026): video._frames dropped gate_pitch / gate_roll, so replays drew flat gates upright. One gate 6 m ahead
    of a level drone at its own height, seen by the chase camera from slightly above and behind: upright, its 1.92 m square ring faces
    the camera; flat (pitch -90 deg), it is seen almost edge-on, a thin slab. Orange pixels in the chase view (insets excluded): the
    flat gate shows well under a third of the upright one's."""
    from dronerl.video import _frames
    counts = []
    for pitch in (0.0, -math.pi / 2):
        G = 2
        z = lambda *sh: torch.zeros(1, *sh)
        st = TrackState(gate_pos=torch.tensor([[(2.0, 0.0, 2.0), (-40.0, 0.0, 2.0)]]), gate_yaw=z(G), gate_pitch=torch.tensor([[pitch, 0.0]]),
                        gate_roll=z(G), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool),
                        box_pos=z(G, 3), box_half=z(G, 3) + 0.3, box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool),
                        start_pos=torch.tensor([[-4.0, 0.0, 2.0]]), start_yaw=z(), n_gates=torch.tensor([G]), gate_last=torch.tensor([[0.0, 1.0]]))
        T = 2
        traj = dict(course=st, cfg=TrackCfg(layout=st), title="t", pos=torch.tensor([[-4.0, 0.0, 2.0]]).repeat(T, 1),
                    quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(T, 1), vel=torch.tensor([[1.0, 0.0, 0.0]]).repeat(T, 1),
                    action=torch.zeros(T, 4), gates_passed=torch.zeros(T, dtype=torch.long))
        f = next(iter(_frames(traj, 50, 1.0, 320, 180, device="cpu"))).astype(int)[40:170, 60:220]
        counts.append(int(((f[..., 0] > 170) & (f[..., 1] > 60) & (f[..., 1] < 170) & (f[..., 2] < 90)).sum()))
    upright, flat = counts
    assert upright > 300 and flat < 0.3 * upright, counts
