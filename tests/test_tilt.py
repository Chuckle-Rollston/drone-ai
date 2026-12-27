"""Tilted gates (pitch and roll): frame convention, pass rule, observations, generator, renderer, and bit-identity of untilted
courses. Expected values come from hand geometry or from float64 rotation matrices built independently of dronerl.course."""
import json
import math
import os

import numpy as np
import pytest
import torch

from dronerl.course import Course, CourseCfg, CourseState, Reason, gate_axes, to_gate

D = math.radians


def rot(yaw, pitch, roll):
    """Independent reference: R = Rz(yaw) Ry(-pitch) Rx(roll) in float64; its columns are the gate's x, y, z axes."""
    cz, sz, cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(-pitch), math.sin(-pitch), math.cos(roll), math.sin(roll)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def test_axes_and_to_gate_match_rotation_matrix():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        y, p, r = (torch.rand(3, generator=g, dtype=torch.float64) * 2 - 1) * torch.tensor([math.pi, D(60), D(60)], dtype=torch.float64)
        R = rot(float(y), float(p), float(r))
        ax = gate_axes(y, p, r)
        for k in range(3):
            np.testing.assert_allclose(ax[k].numpy(), R[:, k], atol=1e-12)
        d = torch.randn(3, generator=g, dtype=torch.float64)
        got = to_gate(*d, y.cos(), y.sin(), p.cos(), p.sin(), r.cos(), r.sin())
        np.testing.assert_allclose(torch.stack(got).numpy(), R.T @ d.numpy(), atol=1e-12)


def test_pitch_30_pass_direction_by_hand():
    x, y, z = gate_axes(torch.tensor(0.0), torch.tensor(D(30)), torch.tensor(0.0))
    assert torch.allclose(x, torch.tensor([math.sqrt(3) / 2, 0, 0.5]))
    assert torch.allclose(z, torch.tensor([-0.5, 0, math.sqrt(3) / 2]))
    assert torch.allclose(y, torch.tensor([0.0, 1, 0]))


def _course(pitch=0.0, roll=0.0, yaw=0.0, centre=(10.0, 0.0, 3.0)):
    c = Course(1, "cpu", CourseCfg(bounds_lo=(-20, -20, 0), bounds_hi=(40, 20, 8)))
    st = c.state
    far = torch.tensor([[[30.0, 0.0, 3.0]]])
    c.state = CourseState(gate_pos=torch.cat((torch.tensor([[centre]]), far), 1), gate_yaw=torch.tensor([[yaw, 0.0]]),
                          cyl_xy=st.cyl_xy, cyl_r=st.cyl_r, cyl_h=st.cyl_h, cyl_on=torch.zeros_like(st.cyl_on),
                          box_pos=st.box_pos, box_half=st.box_half, box_yaw=st.box_yaw, box_on=torch.zeros_like(st.box_on),
                          start_pos=torch.tensor([[0.0, 0.0, 3.0]]), start_yaw=torch.zeros(1),
                          gate_pitch=torch.tensor([[pitch, 0.0]]), gate_roll=torch.tensor([[roll, 0.0]]))
    return c


def _fly(c, a, b, n=200, tilt=True):
    """Check a straight path from a to b in steps of < max_step_len; returns (passed, crashed, reason) of the whole flight."""
    a, b = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    pts = a + (b - a) * torch.linspace(0, 1, n)[:, None]
    passed = crashed = False
    reason = 0
    st = c.state
    for i in range(n - 1):
        path = pts[i:i + 2][None]
        out = c._check(path, st, torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.bool),
                       torch.zeros(1, dtype=torch.bool), tilt=tilt)
        passed |= bool(out["passed"]); crashed |= bool(out["crashed"])
        reason = reason or int(out["reason"])
        if crashed or bool(out["missed"]):          # a pass does not end the flight: the far half of the frame can still be hit
            break
    return passed, crashed, reason


# Horizontal flight at height h above the centre of a gate pitched by p. In the gate's x-z plane the path is the line through
# (h sin p, h cos p) with direction (cos p, -sin p); the nearest part of the top bar is its inner front edge (-d/2, inner), at
# distance |h + (d/2) sin p - inner cos p| from the line. The sphere clears it iff h <= inner cos p - (d/2) sin p - r:
# for p = 30 deg, 0.76 * 0.8660 - 0.05 * 0.5 - 0.17 = 0.4632 m (upright: 0.59 m). The bottom bar is the mirror image (its inner
# back edge, touched just after the plane crossing, so the flight passes and then crashes).
@pytest.mark.parametrize("h,ok", [(0.0, True), (0.45, True), (-0.45, True), (0.475, False), (-0.475, False)])
def test_horizontal_flight_through_pitched_gate(h, ok):
    c = _course(pitch=D(30))
    passed, crashed, reason = _fly(c, (8.0, 0.0, 3.0 + h), (12.0, 0.0, 3.0 + h))
    assert crashed == (not ok) and (passed or not ok)
    if not ok:
        assert reason == Reason.HIT_GATE


def test_same_heights_pass_an_upright_gate():
    c = _course()
    for h in (0.50, -0.50, 0.58):
        assert _fly(c, (8.0, 0.0, 3.0 + h), (12.0, 0.0, 3.0 + h)) == (True, False, 0)
        assert _fly(c, (8.0, 0.0, 3.0 + h), (12.0, 0.0, 3.0 + h), tilt=False) == (True, False, 0)


def test_climb_along_pass_direction():
    c = _course(pitch=D(30))
    x = torch.tensor([math.cos(D(30)), 0, math.sin(D(30))])
    ctr = torch.tensor([10.0, 0.0, 3.0])
    a, b = ctr - 2 * x, ctr + 2 * x
    assert _fly(c, a.tolist(), b.tolist()) == (True, False, 0)
    # the same line flown the wrong way is BACKWARDS
    assert _fly(c, b.tolist(), a.tolist())[2] == Reason.BACKWARDS


# A gate rolled by 45 deg is a diamond. Straight flight along x at lateral offset (y, z): in-plane coordinates
# Y = (y + z) / sqrt 2, Z = (z - y) / sqrt 2, pass iff both |.| < 0.59.
@pytest.mark.parametrize("y,z,up_ok,roll_ok", [(0.70, 0.0, False, True), (0.0, -0.70, False, True), (0.45, 0.45, True, False),
                                               (0.30, 0.20, True, True)])
def test_rolled_gate_is_a_diamond(y, z, up_ok, roll_ok):
    for roll, ok in ((0.0, up_ok), (D(45), roll_ok)):
        c = _course(roll=roll)
        passed, crashed, reason = _fly(c, (8.0, y, 3.0 + z), (12.0, y, 3.0 + z))
        assert passed == ok, (roll, y, z)


def test_yawed_tilted_gate_matches_reference_frame():
    """Random yaw/pitch/roll: a line along the pass direction at in-plane offset (oy, oz) passes iff max(|oy|, |oz|) < 0.59."""
    g = torch.Generator().manual_seed(4)
    for _ in range(12):
        y, p, r = (float(v) for v in (torch.rand(3, generator=g) * 2 - 1) * torch.tensor([math.pi, D(30), D(30)]))
        oy, oz = (float(v) for v in (torch.rand(2, generator=g) * 2 - 1) * 0.75)
        R = rot(y, p, r)
        ctr = np.array([10.0, 0.0, 3.0])
        q = ctr + oy * R[:, 1] + oz * R[:, 2]
        c = _course(pitch=p, roll=r, yaw=y)
        passed, crashed, _ = _fly(c, (q - 2 * R[:, 0]).tolist(), (q + 2 * R[:, 0]).tolist())
        m = max(abs(oy), abs(oz))
        if m < 0.58:
            assert passed and not crashed, (y, p, r, oy, oz)
        elif m > 0.60:
            assert not passed, (y, p, r, oy, oz)


def test_miss_beside_a_pitched_gate():
    c = _course(pitch=D(20))
    passed, crashed, reason = _fly(c, (8.0, 2.0, 3.0), (12.0, 2.0, 3.0))
    assert not passed and not crashed and reason == Reason.MISSED_GATE


# ------------------------------------------------------------------ track, generator, observations
def _tilted_layout(pitch, roll):
    from dronerl.track import TrackState
    G = 3
    gp = torch.tensor([[[10.0, 0.0, 3.0], [25.0, 0.0, 3.0], [40.0, 0.0, 3.0]]])
    z = lambda *s: torch.zeros(1, *s)
    return TrackState(gate_pos=gp, gate_yaw=z(G), cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2,
                      cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3), box_half=z(G, 3) + 0.3, box_yaw=z(G),
                      box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, 2.0]]), start_yaw=z(),
                      n_gates=torch.tensor([G]), gate_last=torch.tensor([[0.0, 0.0, 1.0]]),
                      gate_pitch=torch.tensor([[pitch, -pitch, 0.0]]), gate_roll=torch.tensor([[roll, 0.0, 0.0]]))


def test_corner_observations_encode_tilt():
    """Observation columns 38:62 are the 4 corners of the next two gates in the body frame / 10: compare with R (0, +-g, +-g)."""
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.mathutils import quat_to_mat
    from dronerl.track import TrackCfg
    p, r = D(25), D(-15)
    env = RaceEnv(1, "cpu", EnvCfg(), TrackCfg(layout=_tilted_layout(p, r)), seed=0)
    assert env.course.tilted
    obs, _ = env.observe()
    Rb = quat_to_mat(env.sim.quat)[0].double().numpy()
    pos = env.sim.pos[0].double().numpy()
    gh = CourseCfg().gate_half
    want = []
    for k, (gp, pt, rl) in enumerate(((np.array([10.0, 0, 3]), p, r), (np.array([25.0, 0, 3]), -p, 0.0))):
        R = rot(0.0, pt, rl)
        for cy, cz in ((gh, gh), (-gh, gh), (-gh, -gh), (gh, -gh)):
            want.append(Rb.T @ (gp + cy * R[:, 1] + cz * R[:, 2] - pos) / 10)
    np.testing.assert_allclose(obs[0, 38:62].double().numpy(), np.concatenate(want), atol=2e-5)


def test_untilted_layout_is_not_tilted():
    from dronerl.track import Track, TrackCfg
    t = Track(1, "cpu", TrackCfg(layout=_tilted_layout(0.0, 0.0)))
    assert not t.tilted


@pytest.fixture(scope="module")
def tilted_bank():
    from dronerl.track import Track, TrackCfg
    cfg = TrackCfg(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=6,
                   tilt_share=1.0, tilt_gates=1.0, tilt_max_deg=30.0, tilt_fixed=True)
    t = Track(48, "cpu", cfg, seed=3)
    return t, t.sample(torch.ones(48))


def test_generator_fixed_tilts(tilted_bank):
    from dronerl.coursegen import frame_extent, tilt_ok
    t, st = tilted_bank
    n = st.n_gates
    k = torch.arange(st.gate_yaw.shape[1])[None]
    inner = k < n[:, None] - 1
    m = D(30)
    for a in (st.gate_pitch, st.gate_roll):
        v = a[inner].abs()
        assert bool((((v - m).abs() < 1e-6) | (v == 0)).all())
    tilted = (st.gate_pitch != 0) | (st.gate_roll != 0)
    assert bool(tilted[inner].all())                                       # tilt_gates = 1
    assert not bool(tilted[~inner].any())                                  # the finish and unused columns stay upright
    # frame clear of the ground and the ceiling
    ext = frame_extent(st.gate_pitch, st.gate_roll, t.cfg)
    z = st.gate_pos[..., 2]
    assert bool((z[inner] - ext[inner] >= 0.05 - 1e-5).all()) and bool((z[inner] + ext[inner] <= 7.7 + 1e-5).all())
    assert bool(tilt_ok(st, t.cfg).all())


def test_tilt_ok_rejects_steep_incidence():
    from dronerl.coursegen import tilt_ok
    from dronerl.track import TrackCfg
    st = _tilted_layout(D(30), 0.0)
    cfg = TrackCfg(tilt_share=1.0)
    assert bool(tilt_ok(st, cfg).all())
    st.gate_yaw[0, 0] = D(80)               # pass direction 80 deg off the leg: beyond tilt_incidence_deg = 70
    assert not bool(tilt_ok(st, cfg).any())
    st.gate_yaw[0, 0] = 0.0
    st.gate_pos[0, 0, 2] = 0.9               # lead line 3 m before a 30 deg climbing gate is 0.9 - 1.5 m: under ground
    assert not bool(tilt_ok(st, cfg).any())


# ------------------------------------------------------------------ renderer
def _depth_at(pitch, roll, y, z, W=240):
    """Camera 5 m in front of a gate at (10, 0, 3), looking along +x; depth of the ray through the world point (10, y, 3 + z)."""
    from dronerl.render import Renderer
    from dronerl.track import TrackCfg
    lay = _tilted_layout(pitch, roll)
    cfg = TrackCfg(layout=lay, bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8))
    r = Renderer(cfg, W, W, 60.0, "cpu", compile=False)
    assert r.tilt == (pitch != 0 or roll != 0)
    _, depth = r.render(lay, torch.tensor([[5.0, 0.0, 3.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    col = round(W / 2 - y / 5 * r.focal - 0.5)
    row = round(W / 2 - z / 5 * r.focal - 0.5)
    return float(depth[0, row, col])


def test_render_rolled_gate():
    # (0.86, 0): on the frame of an upright gate, inside the opening of a 45 deg diamond; (0.62, 0.62) the other way round
    assert _depth_at(0.0, 0.0, 0.86, 0.0) == pytest.approx(4.95, abs=0.05)
    assert _depth_at(0.0, D(45), 0.86, 0.0) > 10
    assert _depth_at(0.0, 0.0, 0.62, 0.62) > 10
    assert _depth_at(0.0, D(45), 0.62, 0.62) == pytest.approx(5.0, abs=0.1)


def test_render_pitched_gate():
    # gate pitched by 30 deg (top edge leaning towards the camera). The ray through (10, 0, 3 - 0.7) meets the gate plane
    # (x - 10) cos 30 + (z - 3) sin 30 = 0 at s = 4.33 / 3.98 = 1.088 of the way, x = 10.44, z = 2.239: in-plane
    # Z = -0.761 cos 30 - 0.44 sin 30 = -0.879, on the bottom bar (0.76 .. 0.96), about 5.4 m deep. Upright: in the opening.
    assert _depth_at(0.0, 0.0, 0.0, -0.70) > 10
    assert 5.2 < _depth_at(D(30), 0.0, 0.0, -0.70) < 5.6


# ------------------------------------------------------------------ untilted courses unchanged
def test_untilted_bit_identical_to_before():
    """Fingerprints of rollouts and renders (tests/golden_tilt.py), stored from the code before tilted gates (commit d8c9b3d)."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from golden_tilt import PATH, fingerprints
    want = json.load(open(PATH))
    got = fingerprints()
    for k in want:
        if k in got:
            assert got[k] == want[k], k
