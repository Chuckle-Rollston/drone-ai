"""New course elements (24 Dec 2026): loop-de-loop, horizontal gates, bobbing blocks, sliding gates. Pass rules on hand-built
layouts and paths (expected values from hand geometry and closed-form sinusoids), generator output against hand formulas,
masked resets bit-identical, and no GPU syncs in the hot paths."""
import math

import pytest
import torch

from dronerl.course import Reason, gate_axes
from dronerl.coursegen import hgate_ok, ldl_ok
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import (MovingTrackState, Track, TrackCfg, TrackState, as_moving, dive_legs, element_runs, flat_gates,
                           hgates, ldl_first, ldl_gates, pl3_legs)

INNER, OUTER_HALF, R_DRONE = 0.76, 0.96, 0.17
BOUNDS = dict(bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8))
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=24, pl3_room=True, split_room=True,
           mloop_room=True, hp_room=True, ldl_room=True, gates_hi=10, density_mix=(0.0, 0.0, 0.25, 0.75))


def _state(gates, yaws, pitch=None, N=1, moving=True):
    """N identical rows of a course with the given gates, no obstacles switched on (one box slot per leg, two cylinders)."""
    G = len(gates)
    z = lambda *s: torch.zeros(N, *s)
    st = TrackState(gate_pos=torch.tensor([gates] * N), gate_yaw=torch.tensor([yaws] * N), cyl_xy=z(2 * G, 2) + 50, cyl_r=z(2 * G) + 0.2,
                    cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(N, 2 * G, dtype=torch.bool), box_pos=z(G, 3) + 50, box_half=z(G, 3) + 0.3,
                    box_yaw=z(G), box_on=torch.zeros(N, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, 2.0]] * N),
                    start_yaw=z(), n_gates=torch.full((N,), G), gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]] * N),
                    gate_pitch=None if pitch is None else torch.tensor([pitch] * N), gate_roll=None)
    return as_moving(st) if moving else st


def _straight(a, b, K=6):
    a, b = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return a + (b - a) * torch.linspace(0, 1, K)[:, None]


def _track(st, **kw):
    return Track(st.gate_yaw.shape[0], "cpu", TrackCfg(layout=st, **BOUNDS, **kw))


# ------------------------------------------------------------------ sliding gates: the pass rule at the crossing time
@pytest.mark.parametrize("amp,t_cross,expect", [
    (1.0, 0.0, "pass"),                 # gate at y = 0 when crossed
    (1.0, 1 / 6, "pass"),               # y = sin(pi/6) = 0.5: |rel y| 0.5 < 0.76 - 0.17
    (1.0, 0.25, "hit"),                 # y = 0.707: the sphere (0.707 + 0.17 > 0.76) touches the inner edge
    (1.0, 0.5, "hit"),                  # y = 1.0: inside the bar (0.96 + 0.17 > 1.0)
    (1.5, 0.5, "miss"),                 # y = 1.5: clear of the frame (1.5 - 0.96 > 0.17), within miss_lateral: MISSED_GATE
    (1.5, 1.5, "miss"),                 # y = -1.5
])
def test_sliding_gate_pass_rule_uses_position_at_crossing(amp, t_cross, expect):
    w = math.pi                          # 2 s period
    st = _state([[5.0, 0.0, 2.0], [30.0, 0.0, 2.0]], [0.0, 0.0])
    st.gate_c = st.gate_pos.clone()
    st.gate_mv[0, 0] = torch.tensor([0.0, amp, 0.0, w, 0.0])        # slides along +y (the left edge of a yaw-0 gate)
    tr = _track(st)
    assert tr.mgates
    dt = 0.01
    t0 = torch.tensor([t_cross - dt / 2])  # crosses x = 5 half way through the step
    tr.advance(t0)
    assert torch.allclose(tr.state.gate_pos[0, 0, 1], torch.tensor(amp * math.sin(w * float(t0))), atol=1e-6)
    out = tr.check(_straight([4.95, 0.0, 2.0], [5.05, 0.0, 2.0])[None], torch.tensor([0]), t0=t0, dt=dt)
    got = "pass" if out["passed"] else "hit" if out["crashed"] else "miss" if out["missed"] else "none"
    assert got == expect
    if expect == "hit":
        assert int(out["reason"]) == Reason.HIT_GATE
    if expect == "miss":
        assert int(out["reason"]) == Reason.MISSED_GATE


def test_sliding_gate_long_step_uses_crossing_time_not_step_start():
    """Over a 0.5 s path the gate slides from y = 0.8 (a crash if it stood there) to y = 0 at the crossing (t = 0.25 s): a pass.
    The mirror case (gate at 0 at the step start, 0.8 at the crossing) is a crash."""
    w = 2 * math.pi
    for phase, expect in ((math.pi / 2, "pass"), (0.0, "hit")):
        st = _state([[5.0, 0.0, 2.0], [40.0, 0.0, 2.0]], [0.0, 0.0])
        st.gate_c = st.gate_pos.clone()
        st.gate_mv[0, 0] = torch.tensor([0.0, 0.8, 0.0, w, phase])
        tr = _track(st)
        t0 = torch.tensor([0.0])
        tr.advance(t0)
        y0 = 0.8 * math.sin(phase)
        assert abs(float(tr.state.gate_pos[0, 0, 1]) - y0) < 1e-6
        # 20 m/s along x, x = 5 at t = 0.25 s: gate y = 0.8 sin(pi/2 + phase) = 0 (phase pi/2: sin(pi) = 0) or 0.8 (phase 0)
        out = tr.check(_straight([0.0, 0.0, 2.0], [10.0, 0.0, 2.0], K=11)[None], torch.tensor([0]), t0=t0, dt=0.5)
        got = "pass" if out["passed"] else "hit" if out["crashed"] else "miss" if out["missed"] else "none"
        assert got == expect, (phase, out)


@pytest.mark.parametrize("dz,expect", [(0.4, "pass"), (-0.55, "pass"), (0.7, "hit"), (-1.4, "miss")])
def test_vertically_sliding_gate(dz, expect):
    """Gate sliding up and down, z(t) = 3 + a sin(w t): at the crossing its centre is dz above the drone's line (z = 3)."""
    a, w = 1.5, math.pi / 2
    t_cross = math.asin(dz / a) / w if dz >= 0 else (2 * math.pi + math.asin(dz / a)) / w
    st = _state([[5.0, 0.0, 3.0], [30.0, 0.0, 3.0]], [0.0, 0.0])
    st.gate_c = st.gate_pos.clone()
    st.gate_mv[0, 0] = torch.tensor([0.0, 0.0, a, w, 0.0])
    tr = _track(st)
    t0 = torch.tensor([t_cross - 0.005])
    tr.advance(t0)
    out = tr.check(_straight([4.95, 0.0, 3.0], [5.05, 0.0, 3.0])[None], torch.tensor([0]), t0=t0, dt=0.01)
    got = "pass" if out["passed"] else "hit" if out["crashed"] else "miss" if out["missed"] else "none"
    assert got == expect


def test_sliding_gate_frame_contact_away_from_crossing():
    """A drone hovering beside the plane (x = 4.85, |x| - depth/2 = 0.1 < 0.17) at y = 1.4 is clear while the gate's bar is far,
    and hits it once the gate has slid towards it: bar at y = c + 0.86 (centre line of the 0.2 m bar), contact when
    |1.4 - c| in [0.76 - 0.17, 0.96 + 0.17] = [0.59, 1.13] (and inside x reach), i.e. c >= 0.27."""
    w = math.pi
    for c_at, expect in ((0.0, False), (0.5, True)):
        st = _state([[5.0, 0.0, 2.0], [30.0, 0.0, 2.0]], [0.0, 0.0])
        st.gate_c = st.gate_pos.clone()
        st.gate_mv[0, 0] = torch.tensor([0.0, 1.0, 0.0, w, 0.0])
        tr = _track(st)
        t0 = torch.tensor([math.asin(c_at) / w])
        tr.advance(t0)
        p = torch.tensor([[4.85, 1.4, 2.0]] * 6)
        out = tr.check(p[None], torch.tensor([0]), t0=t0, dt=0.01)
        assert bool(out["crashed"]) == expect


def test_static_layout_unchanged_by_moving_state():
    """The same static gate gives the same result as a plain TrackState (no gate motion code, mgates off)."""
    for moving in (False, True):
        st = _state([[5.0, 0.0, 2.0], [30.0, 0.0, 2.0]], [0.0, 0.0], moving=moving)
        tr = _track(st)
        assert not tr.mgates
        out = tr.check(_straight([4.95, 0.3, 2.0], [5.05, 0.3, 2.0])[None], torch.tensor([0]), t0=torch.tensor([0.1]) if moving else None,
                       dt=0.01)
        assert bool(out["passed"])


# ------------------------------------------------------------------ horizontal gates
def _flat_track(pitch, z=3.0):
    st = _state([[0.0, 0.0, z], [30.0, 0.0, 3.0]], [0.0, 0.0], pitch=[pitch, 0.0], moving=False)
    return _track(st)


@pytest.mark.parametrize("pitch,a,b,expect", [
    (math.pi / 2, [0, 0, 2.95], [0, 0, 3.05], "pass"),          # climbing through the centre
    (math.pi / 2, [0.5, 0, 2.95], [0.5, 0, 3.05], "pass"),      # 0.5 m off centre: 0.5 < 0.76 - 0.17
    (math.pi / 2, [0, -0.55, 2.95], [0, -0.55, 3.05], "pass"),
    (math.pi / 2, [0.68, 0, 2.95], [0.68, 0, 3.05], "hit"),     # 0.68 + 0.17 > 0.76: touches the frame
    (math.pi / 2, [0, 1.3, 2.95], [0, 1.3, 3.05], "miss"),      # clear of the frame (1.3 - 0.96 > 0.17): MISSED_GATE
    (math.pi / 2, [0, 0, 3.05], [0, 0, 2.95], "back"),          # down through a climbing gate: BACKWARDS
    (-math.pi / 2, [0, 0, 3.05], [0, 0, 2.95], "pass"),         # diving through
    (-math.pi / 2, [0.3, 0.3, 3.05], [0.3, 0.3, 2.95], "pass"),
    (-math.pi / 2, [0, 0, 2.95], [0, 0, 3.05], "back"),
    (math.pi / 2, [-0.3, 0, 2.7], [0.3, 0, 3.3], "pass"),        # 45-degree climb, crossing the plane at the centre
])
def test_horizontal_gate_pass_rule(pitch, a, b, expect):
    tr = _flat_track(pitch)
    out = tr.check(_straight(a, b)[None], torch.tensor([0]))
    if expect == "pass":
        assert bool(out["passed"]) and not bool(out["crashed"] | out["missed"])
    elif expect == "hit":
        assert bool(out["crashed"]) and int(out["reason"]) == Reason.HIT_GATE
    elif expect == "miss":
        assert bool(out["missed"]) and int(out["reason"]) == Reason.MISSED_GATE
    else:
        assert bool(out["missed"]) and int(out["reason"]) == Reason.BACKWARDS


def test_flying_over_a_climbing_gate_is_a_miss():
    """Level flight 2.5 m above a climbing gate (pitch +90): more than miss_overshoot (2 m) past its plane within miss_lateral."""
    tr = _flat_track(math.pi / 2)
    out = tr.check(_straight([-0.05, 0, 5.5], [0.05, 0, 5.5])[None], torch.tensor([0]))
    assert bool(out["missed"]) and int(out["reason"]) == Reason.MISSED_GATE


def test_hgate_ok_hand_values():
    assert hgate_ok(1.5)                         # v = sqrt(3 * 9.81 * 1.5) = 6.64 m/s, 4.43 rad/s
    assert not hgate_ok(0.05)                    # v = 1.21 m/s, 24.3 rad/s > 12
    assert abs((3 * 9.81 * 1.5) ** 0.5 / 1.5 - 4.429) < 1e-3


def test_hgate_generator():
    cfg = TrackCfg(**GEN, hg_share=1.0, hg_gates=0.5, hg_max=2)
    st = Track(8, "cpu", cfg, seed=3).sample(torch.ones(128))
    hg = hgates(st)
    assert hg.any(1).float().mean() > 0.5
    f = flat_gates(st)
    G = f.shape[1]
    col = torch.arange(G)[None]
    assert (hg.sum(1) <= 2).all()
    assert not (f[:, 1:] & f[:, :-1]).any()                                   # never two flat gates in a row
    assert not (hg & (col == st.n_gates[:, None] - 1)).any()                  # never the finish
    p = st.gate_pitch[hg]
    assert torch.allclose(p.abs(), torch.full_like(p, math.pi / 2))
    z = st.gate_pos[..., 2][hg]
    assert (z >= 0.7 + 1.5 - 1e-5).all() and (z <= 8 - 0.7 - 1.5 + 1e-5).all()   # room for the turn beyond the gate
    # yaw = heading of the leg into the gate
    prev = torch.cat((st.start_pos[:, None], st.gate_pos[:, :-1]), 1)
    d = (st.gate_pos - prev)[hg]
    assert torch.allclose(torch.atan2(d[:, 1], d[:, 0]), st.gate_yaw[hg], atol=1e-5)
    # version 2: the gate is r in [1.5, 2.5] beyond the approach height along its pass direction (climbing: above the gate before,
    # diving: below it), and the next gate is at the exit level, r further on (hand formulas on the raw heights)
    up = (st.gate_pitch > 0)
    sgn = torch.where(up, 1.0, -1.0)
    nxt = torch.cat((st.gate_pos[:, 1:], st.gate_pos[:, -1:]), 1)
    rise = ((st.gate_pos[..., 2] - prev[..., 2]) * sgn)[hg]
    ext = ((nxt[..., 2] - st.gate_pos[..., 2]) * sgn)[hg]
    assert (rise >= 1.5 - 1e-4).all() and (rise <= 2.5 + 1e-4).all()
    assert torch.allclose(rise, ext, atol=1e-4)
    low = torch.minimum(prev[..., 2], nxt[..., 2])[hg]
    high = torch.maximum(prev[..., 2], nxt[..., 2])[hg]
    assert (low >= 0.7 - 1e-4).all() and (high <= 8 - 0.7 + 1e-4).all()
    # both directions occur
    assert (hg & up).any() and (hg & ~up).any()
    # the gate after a horizontal gate is upright and not horizontal itself
    hg_next = torch.cat((torch.zeros_like(hg[:, :1]), hg[:, :-1]), 1)
    assert not (hg_next & f).any()
    # no obstacle within hg_turn + 1 m of the outer frame edge (plan) of the horizontal gate and of the moved next gate
    reach = 0.96 + 1.5 + 1.0
    near = hg | hg_next
    for xy, R, on in ((st.cyl_xy, st.cyl_r, st.cyl_on), (st.box_pos[..., :2], st.box_half[..., :2].norm(dim=-1), st.box_on)):
        dd = (xy[:, :, None] - st.gate_pos[:, None, :, :2]).norm(dim=-1) - R[..., None]
        assert not ((dd < reach - 1e-4) & on[..., None] & near[:, None]).any()
    # their legs are flat-gate legs: no loop-element treatment
    assert not (pl3_legs(st) & dive_legs(st)).any()


def _hgate_flight(P0, G, P2, yaw, sgn, r, ds=0.01):
    """Kinematic path prev gate P0 -> horizontal gate G -> next gate P2: straight (plan and height) from P0 to the point where the
    quarter turn starts (r before G in plan, at the approach height G_z - sgn r), the quarter circle of radius r into the vertical
    pass through G, the quarter circle out (r beyond G in plan, exit level G_z + sgn r), then straight to P2 and 0.5 m on."""
    f = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0])
    z = torch.tensor([0.0, 0.0, 1.0])
    a = G - r * f - sgn * r * z
    b = G + r * f + sgn * r * z
    seg = lambda p, q: p + torch.linspace(0, 1, max(2, int((q - p).norm() / ds)))[:, None] * (q - p)
    th = torch.linspace(0, math.pi / 2, int(math.pi / 2 * r / ds))
    c1 = (a + sgn * r * z)[None] - (r * th.cos())[:, None] * (sgn * z) + (r * th.sin())[:, None] * f
    c2 = G[None] + (r * (1 - th.cos()))[:, None] * f + (r * th.sin())[:, None] * (sgn * z)
    end = P2 + 0.5 * (P2 - b) / (P2 - b).norm()                      # on through the next gate's plane
    return torch.cat((seg(P0, a), c1, c2, seg(b, end))), len(seg(P0, a)), len(c1) + len(c2)


def test_hgate_v2_is_flyable_on_the_generated_courses():
    """Feasibility of the generated horizontal gates (version 2). With the gate's own turn radius r (= its rise), the scripted path
    of _hgate_flight passes previous gate -> horizontal gate -> next gate with the course rules on every generated horizontal gate
    (obstacles off: the straight parts stand for the planner's route, which goes round them), and its two quarter turns touch no
    obstacle with obstacles on (the generator clears hg_turn + 1 m round the frame). r allows a pass at sqrt(3 g r) >= 6.6 m/s
    (thrust-to-weight 4)."""
    from dronerl.coursegen import hgate_geometry
    cfg = TrackCfg(**GEN, hg_share=1.0, hg_gates=0.5, hg_max=2)
    st = Track(8, "cpu", cfg, seed=11).sample(torch.ones(48))
    hg = hgates(st)
    geo = hgate_geometry(st)
    assert (geo["vmax"][hg] >= 6.6).all()
    tried = 0
    for i, k in torch.nonzero(hg).tolist():
        one = type(st)(**{n: v[i:i + 1].clone() for n, v in vars(st).items()})
        P = one.gate_pos[0]
        P0 = one.start_pos[0] if k == 0 else P[k - 1]
        sgn = 1.0 if float(one.gate_pitch[0, k]) > 0 else -1.0
        pts, a0, nc = _hgate_flight(P0, P[k], P[k + 1], float(one.gate_yaw[0, k]), sgn, float(geo["rise"][i, k]))
        tr = Track(1, "cpu", TrackCfg(layout=one, max_gates=GEN["max_gates"]))      # obstacles on: the turns only
        turn = pts[a0 - 1:a0 + nc + 1]
        ng = torch.tensor([k])
        for a in range(0, len(turn) - 1, 2):
            out = tr.check(turn[a:a + 3][None], ng)
            assert not bool(out["crashed"] | out["missed"]), (i, k, a, Reason(int(out["reason"])).name)
            ng = ng + out["passed"].long()
        assert int(ng) == k + 1                                     # through the horizontal gate
        for n in ("cyl_on", "box_on"):
            setattr(one, n, torch.zeros_like(getattr(one, n)))
        tr = Track(1, "cpu", TrackCfg(layout=one, max_gates=GEN["max_gates"]))      # obstacles off: the whole path
        ng = torch.tensor([k])
        for a in range(0, len(pts) - 1, 2):
            out = tr.check(pts[a:a + 3][None], ng)
            assert not bool(out["crashed"] | out["missed"]), (i, k, a, Reason(int(out["reason"])).name)
            ng = ng + out["passed"].long()
        assert int(ng) == k + 2
        tried += 1
    assert tried >= 20


# ------------------------------------------------------------------ loop-de-loop
def test_ldl_ok_hand_values():
    for R in (1.6, 2.8):
        v = (3 * 9.81 * R) ** 0.5
        assert ldl_ok(R) and v / R < 12
    assert abs((3 * 9.81 * 1.6) ** 0.5 - 6.862) < 1e-3
    assert not ldl_ok(0.1)                       # v = 1.72 m/s, v / R = 17.2 rad/s > 12


def test_ldl_geometry_and_orientations():
    cfg = TrackCfg(**GEN, ldl_share=1.0)
    st = Track(8, "cpu", cfg, seed=5).sample(torch.ones(96))
    j = ldl_first(st)
    assert (j >= 0).float().mean() > 0.6
    for i in torch.nonzero(j >= 0)[:, 0].tolist():
        k = int(j[i])
        P = st.gate_pos[i, k:k + 5].double()
        y0 = float(st.gate_yaw[i, k])
        f = torch.tensor([math.cos(y0), math.sin(y0), 0.0], dtype=torch.float64)
        l = torch.tensor([-math.sin(y0), math.cos(y0), 0.0], dtype=torch.float64)
        R = float(P[2, 2] - P[0, 2]) / 2
        assert 1.6 - 1e-4 <= R <= 2.8 + 1e-4
        e, s = float((P[4] - P[0]) @ f), float((P[4] - P[0]) @ l)
        assert -1e-4 <= e <= 1.5 + 1e-4 and 1.92 - 1e-4 <= abs(s) <= 3.0 + 1e-4
        for q, (al, up) in enumerate(((0, 0), (1, 1), (0, 2), (-1, 1), (0, 0))):
            d = P[q] - P[0]
            assert abs(float(d @ f) - (al * R + e * q / 4)) < 1e-4
            assert abs(float(d @ l) - s * q / 4) < 1e-4
            assert abs(float(d[2]) - up * R) < 1e-4
        x = gate_axes(st.gate_yaw[i, k:k + 5], st.gate_pitch[i, k:k + 5], st.gate_roll[i, k:k + 5])[0].double()
        fz = torch.tensor([0, 0, 1.0], dtype=torch.float64)
        for q, want in enumerate((f, fz, -f, -fz, f)):
            assert torch.allclose(x[q], want, atol=1e-5), (q, x[q], want)
        assert float(P[0, 2]) >= 1.2 - 1e-4                                  # G1 frame bottom 0.24 m above the ground
        assert float(P[2, 2]) + 0.96 <= 8.0 - 0.1 + 1e-4                     # G3 frame top 0.1 m under the ceiling
        assert float((P[4, :2] - P[0, :2]).norm()) >= 1.92 - 1e-4           # G5 never on G1: the frames do not overlap
        assert ldl_ok(R)
    # ldl legs are flat-gate legs, not three-gate-loop legs, and no loop run is reported for them
    g = ldl_gates(st)
    assert not (pl3_legs(st) & g).any()
    plain = (j >= 0) & ~(flat_gates(st) & ~g).any(1)
    assert (element_runs(st)[0][plain] == -1).all()


def test_ldl_pass_sequence_on_a_hand_flown_circle():
    """A drone following the loop's circle (with the drift) passes G1..G5 in order with the rules of course.py."""
    cfg = TrackCfg(**GEN, ldl_share=1.0)
    st = Track(8, "cpu", cfg, seed=5).sample(torch.ones(64))
    j = ldl_first(st)
    i = int(torch.nonzero(j >= 0)[0, 0])
    k = int(j[i])
    one = type(st)(**{n: v[i:i + 1] for n, v in vars(st).items()})
    for n in ("cyl_on", "box_on"):
        setattr(one, n, torch.zeros_like(getattr(one, n)))
    tr = Track(1, "cpu", TrackCfg(layout=one, **{kk: v for kk, v in GEN.items() if kk in ("max_gates",)}))
    P = one.gate_pos[0, k:k + 5]
    y0 = float(one.gate_yaw[0, k])
    f = torch.tensor([math.cos(y0), math.sin(y0), 0.0])
    l = torch.tensor([-math.sin(y0), math.cos(y0), 0.0])
    R = float(P[2, 2] - P[0, 2]) / 2
    e, s = float((P[4] - P[0]) @ f), float((P[4] - P[0]) @ l)
    th = torch.linspace(-0.3, 2 * math.pi + 0.3, 4000)
    frac = (th / (2 * math.pi)).clamp(0, 1)
    pts = P[0] + (R * th.sin() + e * frac)[:, None] * f + (s * frac)[:, None] * l + (R * (1 - th.cos()))[:, None] * torch.tensor([0, 0, 1.0])
    ng = torch.tensor([k])
    for a in range(len(pts) - 1):
        out = tr.check(pts[a:a + 2][None], ng)
        assert not bool(out["crashed"] | out["missed"]), (a, out)
        ng = ng + out["passed"].long()
    assert int(ng) == k + 5


# ------------------------------------------------------------------ bobbing blocks
@pytest.mark.parametrize("zc,hit", [(3.0, False), (2.6, True), (3.38, False), (2.86, True)])
def test_bobbing_box_hit_at_its_height_then(zc, hit):
    """Box half height 0.5, drone sphere at z = 2.2 flying through the box's plan position: contact when its bottom
    zc - 0.5 <= 2.2 + 0.17, i.e. zc <= 2.87. z(t) = 3 + 0.8 sin(w t)."""
    a, w = 0.8, 1.0
    st = _state([[20.0, 0.0, 2.0], [40.0, 0.0, 2.0]], [0.0, 0.0])
    st.box_pos[0, 0] = torch.tensor([5.0, 0.0, 3.0])
    st.box_c[0, 0] = torch.tensor([5.0, 0.0])
    st.box_half[0, 0] = torch.tensor([0.3, 0.3, 0.5])
    st.box_on[0, 0] = True
    st.box_cz = st.box_pos[..., 2].clone()
    st.box_zmv[0, 0] = torch.tensor([a, w, 0.0])
    tr = _track(st, vmove_share=1e-9)
    assert tr.vbox
    s = (zc - 3.0) / a
    t = math.asin(s) / w if s >= 0 else (math.pi - math.asin(s)) / w
    t0 = torch.tensor([t - 0.005])
    tr.advance(t0)
    assert abs(float(tr.state.box_pos[0, 0, 2]) - (3 + a * math.sin(w * float(t0)))) < 1e-5
    out = tr.check(_straight([4.95, 0.0, 2.2], [5.05, 0.0, 2.2])[None], torch.tensor([0]), t0=t0, dt=0.01)
    assert bool(out["crashed"]) == hit
    if hit:
        assert int(out["reason"]) == Reason.HIT_BOX
    # vertical velocity reported for the critic
    vz = float(tr.vel[1][0, 0, 2])
    assert abs(vz - a * w * math.cos(w * float(t0))) < 1e-5


def test_vmotion_generator_bounds():
    cfg = TrackCfg(**GEN, vmove_share=1.0)
    tr = Track(8, "cpu", cfg, seed=2)
    st = tr.sample(torch.ones(64))
    assert isinstance(st, MovingTrackState)
    bob = st.box_zmv[..., 0] != 0
    assert bob.any()
    assert (st.box_on[bob]).all() and (st.box_mv[..., :2].abs().sum(-1)[bob] == 0).all()
    a, hz, cz = st.box_zmv[..., 0][bob], st.box_half[..., 2][bob], st.box_cz[bob]
    assert (cz - hz - a >= 0.3 - 1e-5).all() and (cz + hz + a <= 7.8 + 1e-5).all()
    v = a * st.box_zmv[..., 1][bob]
    assert (v >= 0.3 - 1e-4).all() and (v <= 1.2 + 1e-4).all()
    xy0 = st.box_pos[..., :2].clone()
    tr.state = st
    tr.vbox = True
    for t in (0.0, 0.7, 3.1):
        tr.advance(torch.full((64,), t))
        assert torch.equal(tr.state.box_pos[..., :2], xy0)                      # plan positions never change
        z = tr.state.box_pos[..., 2]
        assert torch.allclose(z[bob], cz + a * torch.sin(st.box_zmv[..., 1][bob] * t + st.box_zmv[..., 2][bob]), atol=1e-5)


def test_gate_motion_generator_clearances():
    cfg = TrackCfg(**GEN, mg_share=1.0)
    st = Track(8, "cpu", cfg, seed=4).sample(torch.ones(64))
    sl = (st.gate_mv[..., :3] != 0).any(-1)
    assert sl.any()
    col = torch.arange(st.gate_yaw.shape[1])[None]
    assert not (sl & (col >= st.n_gates[:, None] - 1)).any()                   # never the finish
    assert (st.gate_pitch[sl] == 0).all() and (st.gate_roll[sl] == 0).all()
    a = st.gate_mv[..., :3].norm(dim=-1)
    assert (a[sl] >= 0.25 - 1e-5).all() and (a[sl] <= 1.0 + 1e-5).all()
    T = 2 * math.pi / st.gate_mv[..., 3][sl]
    assert (T >= 2.0 - 1e-4).all() and (T <= 5.0 + 1e-4).all()
    d = st.gate_mv[..., :3] / a.clamp(min=1e-9)[..., None]
    vert = sl & (d[..., 2].abs() > 0.99)
    lat = sl & ~vert
    lo = st.gate_c[..., 2] - a - 0.96
    hi = st.gate_c[..., 2] + a + 0.96
    assert (lo[vert] >= 0.1 - 1e-4).all() and (hi[vert] <= 7.9 + 1e-4).all()
    # sideways: brute force over the travel, every obstacle's bounding circle keeps R + 0.96 + 0.6 from the gate centre's path
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)
    R = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    for i, g in torch.nonzero(lat).tolist():
        ts = torch.linspace(-1, 1, 201)[:, None]
        path = st.gate_c[i, g, :2] + ts * st.gate_mv[i, g, :2]
        dist = (xy[i][on[i]][None] - path[:, None]).norm(dim=-1).amin(0) - R[i][on[i]]
        assert (dist >= 0.96 + 0.6 - 1e-3).all()
        # lateral slides are along the gate's left edge
        y = float(st.gate_yaw[i, g])
        assert abs(float(d[i, g, 0] * math.cos(y) + d[i, g, 1] * math.sin(y))) < 1e-5


# ------------------------------------------------------------------ old courses unchanged
def test_pl3_legs_unchanged_on_courses_without_new_elements():
    """The flat-gate exclusion added to pl3_legs changes nothing on courses with the earlier elements (dives included)."""
    cfg = TrackCfg(**GEN, pl3_share=0.4, split_share=0.5, split_pl3=True, mloop_share=0.3, hp_share=0.3, dive_share=0.4)
    st = Track(8, "cpu", cfg, seed=7).sample(torch.ones(128))
    p, y = st.gate_pos, st.gate_yaw
    close = (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1) < 8.5
    opp = torch.cos(y[:, 1:] - y[:, :-1]) < -0.866
    real = torch.arange(1, p.shape[1])[None] < st.n_gates[:, None]
    old = torch.cat((torch.zeros_like(close[:, :1]), close & opp & real), 1)
    assert torch.equal(pl3_legs(st), old)
    assert flat_gates(st).any()                                                  # the batch has dives


# ------------------------------------------------------------------ resets and syncs
MIX = dict(GEN, ldl_share=0.4, hg_share=0.4, vmove_share=0.5, mg_share=0.5, pl3_share=0.3, move_share=0.2)


def test_masked_track_reset_bit_identical():
    tr = Track(32, "cpu", TrackCfg(**MIX), seed=1)
    before = {k: v.clone() for k, v in vars(tr.state).items()}
    mask = torch.arange(32) % 2 == 0
    tr.reset(mask, torch.ones(32))
    for k, v in vars(tr.state).items():
        assert torch.equal(v[~mask], before[k][~mask]), k
    assert any(not torch.equal(v[mask], before[k][mask]) for k, v in vars(tr.state).items())


def test_masked_env_reset_bit_identical_with_moving_gates():
    env = RaceEnv(16, "cpu", EnvCfg(priv_gate_vel=True, priv_obst_vel=True, actor_motion=True), TrackCfg(**MIX), seed=3, auto_reset=False)
    env.fixed_difficulty = 1.0
    act = torch.zeros(16, 4)
    act[:, 0] = env.sim.hover_action()
    for _ in range(5):
        env.step(act)
    snap = {k: v.clone() for k, v in vars(env.course.state).items()}
    sim = env.sim.get_state().clone()
    obs0, priv0 = env.observe()
    mask = torch.arange(16) < 8
    env.reset_mask(mask)
    obs1, priv1 = env.observe()
    keep = ~mask
    assert torch.equal(env.sim.get_state()[keep], sim[keep])
    for k, v in vars(env.course.state).items():
        assert torch.equal(v[keep], snap[k][keep]), k
    assert torch.equal(obs1[keep], obs0[keep]) and torch.equal(priv1[keep], priv0[keep])


def test_priv_gate_velocity_matches_finite_difference():
    st = _state([[5.0, 0.0, 3.0], [30.0, 0.0, 3.0], [50.0, 0.0, 3.0]], [0.0, 0.0, 0.0])
    st.gate_c = st.gate_pos.clone()
    st.gate_mv[0, 0] = torch.tensor([0.0, 0.7, 0.0, 2.0, 0.3])
    st.gate_mv[0, 1] = torch.tensor([0.0, 0.0, 0.5, 1.5, 1.0])
    base = RaceEnv(1, "cpu", EnvCfg(), TrackCfg(layout=st, **BOUNDS), seed=0, auto_reset=False)
    env = RaceEnv(1, "cpu", EnvCfg(priv_gate_vel=True), TrackCfg(layout=st, **BOUNDS), seed=0, auto_reset=False)
    assert env.priv_dim == base.priv_dim + 6
    t, h = 0.4, 1e-3
    env.course.advance(torch.tensor([t + h]))
    p1 = env.course.state.gate_pos.clone()
    env.course.advance(torch.tensor([t - h]))
    p0 = env.course.state.gate_pos.clone()
    env.course.advance(torch.tensor([t]))
    fd = (p1 - p0)[0, :2] / (2 * h)
    _, priv = env.observe()
    from dronerl.mathutils import quat_to_mat
    Rm = quat_to_mat(env.sim.quat)[0]
    got = priv[0, -6:].view(2, 3) @ Rm.T                                        # body -> world
    assert torch.allclose(got, fd, atol=2e-3)


# ------------------------------------------------------------------ actor motion inputs (25 Dec 2026)
def test_actor_motion_columns_are_gate_and_obstacle_velocities():
    """The 24 appended actor columns: next two gates' velocities, then the 6 obstacle slots', body frame, / 5. Expected values from
    finite differences of the positions (gates) and the closed-form sinusoid (a moving cylinder); the critic input is unchanged."""
    st = _state([[5.0, 0.0, 3.0], [30.0, 0.0, 3.0], [50.0, 0.0, 3.0]], [0.0, 0.0, 0.0])
    st.gate_c = st.gate_pos.clone()
    st.gate_mv[0, 0] = torch.tensor([0.0, 0.7, 0.0, 2.0, 0.3])
    st.gate_mv[0, 1] = torch.tensor([0.0, 0.0, 0.5, 1.5, 1.0])
    st.cyl_xy[0, 0] = torch.tensor([3.0, 1.0])
    st.cyl_c[0, 0] = torch.tensor([3.0, 1.0])
    st.cyl_on[0, 0] = True
    st.cyl_mv[0, 0] = torch.tensor([0.0, 0.6, 1.2, 0.0])                    # y(t) = 1 + 0.6 sin(1.2 t)
    base = RaceEnv(1, "cpu", EnvCfg(), TrackCfg(layout=st, move_share=1e-9, **BOUNDS), seed=0, auto_reset=False)
    env = RaceEnv(1, "cpu", EnvCfg(actor_motion=True), TrackCfg(layout=st, move_share=1e-9, **BOUNDS), seed=0, auto_reset=False)
    assert env.obs_dim == base.obs_dim + 24 and env.priv_dim == base.priv_dim and env.raw_from == base.raw_from
    t, h = 0.4, 1e-3
    env.course.advance(torch.tensor([t + h]))
    p1 = env.course.state.gate_pos.clone()
    env.course.advance(torch.tensor([t - h]))
    p0 = env.course.state.gate_pos.clone()
    env.course.advance(torch.tensor([t]))
    base.course.advance(torch.tensor([t]))
    obs, priv = env.observe()
    obs_b, priv_b = base.observe()
    assert torch.equal(obs[:, :base.obs_dim], obs_b) and torch.equal(priv, priv_b)
    from dronerl.mathutils import quat_to_mat
    Rm = quat_to_mat(env.sim.quat)[0]
    tail = obs[0, -24:].view(8, 3) * 5 @ Rm.T                                # body -> world, m/s
    fd = (p1 - p0)[0, :2] / (2 * h)
    assert torch.allclose(tail[:2], fd, atol=2e-3)
    # window slots (two cylinders and one box per leg): cylinders of the next leg, then of the current one, then the boxes; cylinder 0
    # (current leg 0) is window slot 2, row 2 + 2 of the tail
    assert torch.allclose(tail[4], torch.tensor([0.0, 0.6 * 1.2 * math.cos(1.2 * t), 0.0]), atol=1e-4)
    others = torch.cat((tail[2:4], tail[5:]))
    assert torch.equal(others, torch.zeros_like(others))                     # slots off or static


def test_actor_motion_static_courses_bit_identical_and_graft_acts_identically():
    """On static courses the appended columns are zero and everything else (simulation, the other observation columns, rewards) is
    bit-identical to actor_motion=False; a checkpoint grafted onto the wider actor gives the same actions, also for non-zero motion
    inputs (zero-initialised columns)."""
    from dronerl.ppo import ActorCritic, graft_wider_inputs
    cfg = dict(GEN, pl3_share=0.3, ldl_share=0.3, hg_share=0.3)
    a = RaceEnv(16, "cpu", EnvCfg(bank_size=48), TrackCfg(**cfg), seed=4, auto_reset=True)
    b = RaceEnv(16, "cpu", EnvCfg(bank_size=48, actor_motion=True), TrackCfg(**cfg), seed=4, auto_reset=True)
    a.set_curriculum(1.0)
    b.set_curriculum(1.0)
    g = torch.Generator().manual_seed(0)
    for _ in range(30):
        act = torch.rand(16, 4, generator=g) * 2 - 1
        oa, pa, ra, da, *_ = a.step(act)
        ob, pb, rb, db, *_ = b.step(act)
        assert torch.equal(ob[:, :a.obs_dim], oa) and torch.equal(pb, pa) and torch.equal(ra, rb) and torch.equal(da, db)
        assert torch.equal(ob[:, a.obs_dim:], torch.zeros_like(ob[:, a.obs_dim:]))
    torch.manual_seed(1)
    old = ActorCritic(a.obs_dim, a.priv_dim, raw_from=a.raw_from, obst_enc="pool")
    for m in (old.obs_norm, old.priv_norm):
        m.mean.normal_()
        m.var.uniform_(0.5, 2)
    new = ActorCritic(b.obs_dim, b.priv_dim, raw_from=b.raw_from, obst_enc="pool")
    sd = old.state_dict()
    done = graft_wider_inputs(sd, new.state_dict())
    assert "actor.0.weight" in done and "obs_norm.mean" in done
    new.load_state_dict(sd)
    x = torch.randn(64, b.obs_dim)
    with torch.no_grad():
        assert torch.equal(new.act_mean(x), old.act_mean(x[:, :a.obs_dim]))


# ------------------------------------------------------------------ horizontal-gate shaping (25 Dec 2026)
def _hg_env(**cfg):
    """A climbing horizontal gate at (10, 0, 4) (pitch +90 deg, yaw 0), the second gate (the first at (0, 0, 2) is behind the drone and
    counted as passed), then an upright one; drone placed by the caller."""
    st = _state([[-2.0, 0.0, 2.0], [10.0, 0.0, 4.0], [22.0, 0.0, 6.0], [40.0, 0.0, 6.0]], [0.0] * 4, pitch=[0.0, math.pi / 2, 0.0, 0.0])
    env = RaceEnv(1, "cpu", EnvCfg(dive_shape=True, **cfg), TrackCfg(layout=st, hg_share=1e-9, **BOUNDS), seed=0, auto_reset=False)
    env.next_gate = torch.ones_like(env.next_gate)
    return env


def test_hg_waypoint_is_on_the_pass_axis_below_a_climbing_gate():
    """hg_wp 1.5: the progress target is (10, 0, 4 - 1.5) until the drone is within hg_wp_tol, then the gate centre."""
    env = _hg_env(hg_wp=1.5, hg_wp_tol=0.5)
    gate = env.course.state.gate_pos[:, 1].clone()
    env.sim.pos = torch.tensor([[2.0, 0.0, 2.0]])
    assert torch.allclose(env._dive_target(gate), torch.tensor([[10.0, 0.0, 2.5]]), atol=1e-5)
    env.sim.pos = torch.tensor([[9.8, 0.0, 2.3]])                # 0.28 m from it: accepted
    assert torch.allclose(env._dive_target(gate), torch.tensor([[10.0, 0.0, 4.0]]), atol=1e-5)
    assert torch.allclose(env._dive_target(gate), torch.tensor([[10.0, 0.0, 4.0]]), atol=1e-5)    # kept for the leg
    off = _hg_env()                                               # hg_wp 0: dive_wp 0.6 as before
    off.sim.pos = torch.tensor([[2.0, 0.0, 2.0]])
    assert torch.allclose(off._dive_target(gate), torch.tensor([[10.0, 0.0, 3.4]]), atol=1e-5)


@pytest.mark.parametrize("vx,vz", [(0.0, 8.0), (5.0, 5.0)])
def test_hg_align_bonus_is_k_times_the_cosine_to_the_pass_direction(vx, vz):
    """Drone 4 cm under the opening's centre moving (vx, 0, vz): it passes in the first step; the reward difference between
    k_hg_align 10 and 0 is 10 * vz / |v| of the velocity after the step (pass direction +z)."""
    out = []
    for k in (10.0, 0.0):
        env = _hg_env(k_hg_align=k)
        env.sim.pos = torch.tensor([[10.0 - 0.04 * vx / max(vz, 1e-6), 0.0, 3.96]])
        env.sim.vel = torch.tensor([[vx, 0.0, vz]])
        act = torch.zeros(1, 4)
        act[:, 0] = env.sim.hover_action()
        _, _, rew, done, _, info = env.step(act)
        assert int(env.next_gate) == 2 and not bool(done)
        out.append((float(rew), env.sim.vel[0].clone()))
    v = out[0][1]
    assert abs((out[0][0] - out[1][0]) - 10.0 * float(v[2] / v.norm())) < 1e-4


def test_hg_speed_penalty_is_k_times_the_excess_over_the_cap_near_a_horizontal_gate():
    """2 m (plan) short of the horizontal gate at 12 m/s level: reward(k_hg_speed=1) - reward(0) = -(|v| - 8) with v the velocity
    after the step; 6 m away (beyond hg_brake_dist 4) it is 0."""
    for x0, near in ((8.0, True), (4.0, False)):
        out = []
        for k in (1.0, 0.0):
            env = _hg_env(k_hg_speed=k, hg_vcap=8.0, hg_brake_dist=4.0)
            env.sim.pos = torch.tensor([[x0, 0.0, 2.0]])
            env.sim.vel = torch.tensor([[12.0, 0.0, 0.0]])
            act = torch.zeros(1, 4)
            act[:, 0] = env.sim.hover_action()
            _, _, rew, done, _, _ = env.step(act)
            assert not bool(done) and int(env.next_gate) == 1
            out.append((float(rew), float(env.sim.vel[0].norm())))
        want = -(out[0][1] - 8.0) if near else 0.0
        assert abs((out[0][0] - out[1][0]) - want) < 1e-4


def test_hg_flat_fast_pays_the_full_gate_bonus_on_horizontal_gates():
    """A vertical pass through the horizontal gate 1 s into the leg: with r_gate_fast 60, gate_tau 1 the bonus is 60 exp(-1); with
    hg_flat_fast it is 60, so the difference is 60 (1 - 1/e)."""
    out = []
    for flat in (True, False):
        env = _hg_env(r_gate_fast=60.0, gate_tau=1.0, hg_flat_fast=flat)
        env.leg_steps = torch.full_like(env.leg_steps, 99)         # +1 in the step: 100 steps = 1 s
        env.sim.pos = torch.tensor([[10.0, 0.0, 3.96]])
        env.sim.vel = torch.tensor([[0.0, 0.0, 8.0]])
        act = torch.zeros(1, 4)
        act[:, 0] = env.sim.hover_action()
        _, _, rew, _, _, _ = env.step(act)
        assert int(env.next_gate) == 2
        out.append(float(rew))
    assert abs((out[0] - out[1]) - 60.0 * (1 - math.exp(-1.0))) < 1e-3


def test_hg_speed_ramp_caps_at_vcap_plus_slope_times_the_3d_distance():
    """hg_vramp 1: 8 m (plan) before the gate at (10, 0, 4), 2 m below it, at 20 m/s: the cap is 9 + 1 * d (d the 3D distance after
    the step), the penalty k (|v| - cap); at 9 m/s nothing."""
    for v0 in (20.0, 9.0):
        out = []
        for k in (1.0, 0.0):
            env = _hg_env(k_hg_speed=k, hg_vcap=9.0, hg_vramp=1.0, hg_brake_dist=12.0)
            env.sim.pos = torch.tensor([[2.0, 0.0, 2.0]])
            env.sim.vel = torch.tensor([[v0, 0.0, 0.0]])
            act = torch.zeros(1, 4)
            act[:, 0] = env.sim.hover_action()
            _, _, rew, _, _, _ = env.step(act)
            p, v = env.sim.pos[0], env.sim.vel[0]
            d = float((p - torch.tensor([10.0, 0.0, 4.0])).norm())
            out.append((float(rew), float(v.norm()), d))
        want = -max(0.0, out[0][1] - (9.0 + out[0][2]))
        assert abs((out[0][0] - out[1][0]) - want) < 1e-4
        assert (want < -2.0) if v0 == 20.0 else want == 0.0     # cap ~17 m/s at ~8 m


def test_hg_start_puts_the_drone_on_the_approach_line_of_the_first_horizontal_gate():
    """hg_start 1 on the _hg_env layout (gate 0 at (-2, 0, 2), horizontal gate 1 at (10, 0, 4), plan lead-in 12 m): every reset starts
    at y = 0, z = 2, x = 10 - d with d in [8, 11] (15 capped at lead-in - 1), flying +x at 6-10 m/s, heading 0, next gate 1."""
    st = _state([[-2.0, 0.0, 2.0], [10.0, 0.0, 4.0], [22.0, 0.0, 6.0], [40.0, 0.0, 6.0]], [0.0] * 4, pitch=[0.0, math.pi / 2, 0.0, 0.0])
    env = RaceEnv(64, "cpu", EnvCfg(dive_shape=True, hg_start=1.0), TrackCfg(layout=st, hg_share=1e-9, **BOUNDS), seed=3, auto_reset=True)
    env.reset_mask(torch.ones(64, dtype=torch.bool))
    p, v = env.sim.pos, env.sim.vel
    assert torch.all(env.next_gate == 1)
    assert torch.allclose(p[:, 1], torch.zeros(64), atol=1e-5) and torch.allclose(p[:, 2], torch.full((64,), 2.0), atol=1e-5)
    assert torch.all(p[:, 0] >= 10 - 11 - 1e-4) and torch.all(p[:, 0] <= 10 - 8 + 1e-4)
    assert p[:, 0].max() - p[:, 0].min() > 1.0                         # the distance is drawn
    sp = v.norm(dim=1)
    assert torch.all(sp >= 6 - 1e-4) and torch.all(sp <= 10 + 1e-4) and torch.allclose(v[:, 1:], torch.zeros(64, 2), atol=1e-5)
    off = RaceEnv(64, "cpu", EnvCfg(dive_shape=True), TrackCfg(layout=st, hg_share=1e-9, **BOUNDS), seed=3, auto_reset=True)
    off.reset_mask(torch.ones(64, dtype=torch.bool))
    assert torch.all(off.next_gate == 0)


def test_hg_start_dive_starts_before_the_first_diving_horizontal_gate():
    """Climbing horizontal gate 1 at (10, 0, 4), upright gate 2 at (22, 0, 6), diving horizontal gate 3 at (34, 0, 4), plan legs 12 m.
    hg_start 1, hg_start_dive 1: every reset is on gate 3's approach line from gate 2: y = 0, z = 6, x = 34 - d with d in [8, 11],
    next gate 3. hg_start_dive 0.5: both gates 1 and 3 occur (about half each)."""
    gates = [[-2.0, 0.0, 2.0], [10.0, 0.0, 4.0], [22.0, 0.0, 6.0], [34.0, 0.0, 4.0], [46.0, 0.0, 2.0], [58.0, 0.0, 2.0]]
    st = _state(gates, [0.0] * 6, pitch=[0.0, math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0])
    env = RaceEnv(256, "cpu", EnvCfg(dive_shape=True, hg_start=1.0, hg_start_dive=1.0), TrackCfg(layout=st, hg_share=1e-9, **BOUNDS),
                  seed=3, auto_reset=True)
    env.reset_mask(torch.ones(256, dtype=torch.bool))
    p = env.sim.pos
    assert torch.all(env.next_gate == 3)
    assert torch.allclose(p[:, 1], torch.zeros(256), atol=1e-5) and torch.allclose(p[:, 2], torch.full((256,), 6.0), atol=1e-5)
    assert torch.all(p[:, 0] >= 34 - 11 - 1e-4) and torch.all(p[:, 0] <= 34 - 8 + 1e-4)
    half = RaceEnv(256, "cpu", EnvCfg(dive_shape=True, hg_start=1.0, hg_start_dive=0.5), TrackCfg(layout=st, hg_share=1e-9, **BOUNDS),
                   seed=3, auto_reset=True)
    half.reset_mask(torch.ones(256, dtype=torch.bool))
    n3 = int((half.next_gate == 3).sum())
    assert torch.all((half.next_gate == 1) | (half.next_gate == 3)) and 90 < n3 < 166     # binomial(256, 0.5): mean 128, sd 8


def test_hg_waypoint_on_a_slanted_line_through_the_opening():
    """hg_wp 3, hg_wp_angle 35 on the climbing gate at (10, 0, 4) approached along +x: the target is (10 - 3 cos 35, 0, 4 - 3 sin 35)
    (behind and below on a 35 deg climb line through the centre), then the gate once within hg_wp_tol."""
    env = _hg_env(hg_wp=3.0, hg_wp_angle=35.0, hg_wp_tol=0.5)
    gate = env.course.state.gate_pos[:, 1].clone()
    c, sn = math.cos(math.radians(35)), math.sin(math.radians(35))
    env.sim.pos = torch.tensor([[0.0, 0.0, 2.0]])
    assert torch.allclose(env._dive_target(gate), torch.tensor([[10 - 3 * c, 0.0, 4 - 3 * sn]]), atol=1e-5)
    env.sim.pos = torch.tensor([[10 - 3 * c + 0.2, 0.0, 4 - 3 * sn]])
    assert torch.allclose(env._dive_target(gate), gate, atol=1e-5)


from torch.utils._python_dispatch import TorchDispatchMode


class _NoSync(TorchDispatchMode):
    """Raise on every op that forces a host sync on a GPU: reading a value to Python (.item(), bool/int/float(), .tolist():
    aten._local_scalar_dense), nonzero / boolean-mask indexing / masked_select (data-dependent shapes)."""
    BAD = ("_local_scalar_dense", "nonzero", "masked_select", "nonzero_static", "unique", "_unique2")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name in self.BAD:
            raise AssertionError(f"GPU sync in hot path: aten.{name}")
        if name in ("index", "index_put", "index_put_"):
            idx = args[1] if len(args) > 1 else []
            if any(isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in idx):
                raise AssertionError(f"GPU sync in hot path: boolean-mask aten.{name}")
        return func(*args, **(kwargs or {}))


def test_no_gpu_sync_in_hot_paths():
    """RaceEnv.step / observe, Track.check / advance / leg_moving and the live re-plan on courses with every new element."""
    cfg = EnvCfg(priv_gate_vel=True, priv_obst_vel=True, k_xt=0.05, xt_moving_off=True, dive_shape=True, pl3_shape=True, route_obs=6,
                 route_replan=4, actor_motion=True, hg_wp=1.2, k_hg_align=10.0, k_hg_speed=0.2, hg_flat_fast=True, r_gate_fast=60.0, hg_vramp=0.8, hg_brake_dist=12.0, hg_wp_angle=35.0)
    env = RaceEnv(32, "cpu", cfg, TrackCfg(**MIX), seed=5, auto_reset=False)
    env.fixed_difficulty = 1.0
    act = torch.zeros(32, 4)
    act[:, 0] = 0.3
    env.step(act)                                    # first call caches (sweep sample times etc.)
    with _NoSync():
        for _ in range(3):
            env.step(act)
            env.observe()
            env.course.advance(env.steps * 0.01)
            env.course.check(env.sim.last_path, env.next_gate, t0=env.steps * 0.01, dt=0.01)
