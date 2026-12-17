"""Tilted gates: one frame convention everywhere, the old results unchanged at tilt 0, rules, observations, pictures (CPU)."""
import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.course import Course, CourseCfg, CourseState, Reason, gate_axes, to_gate
from dronerl.courses import load, make, problems, save
from dronerl.env import EnvCfg, RaceEnv
from dronerl.evaluate import evaluate
from dronerl.mathutils import quat_from_euler
from dronerl.pilot import Pilot
from dronerl.render import SIGN_HALF, Renderer
from dronerl.track import Track, TrackCfg, gate_z_range

HERE = os.path.dirname(os.path.abspath(__file__))


def test_untilted_courses_are_bit_for_bit_as_before():
    """Rollouts (observations, rewards, events) and renders of two-gate, long, marked and file courses, fingerprinted with the
    code before tilted gates existed (tests/golden.py, commit 82504d8)."""
    from golden import fingerprints
    assert fingerprints() == json.load(open(os.path.join(HERE, "data", "tilt0_golden.json")))


def test_frame_convention():
    yaw, tilt = torch.tensor([0.3, 0.3, -1.0, 2.0]), torch.tensor([0.0, math.pi / 2, -math.pi / 2, 0.7])
    x, y, z = gate_axes(yaw, tilt)
    M = torch.stack((x, y, z), -1)
    assert torch.allclose(M.transpose(1, 2) @ M, torch.eye(3).expand(4, 3, 3), atol=1e-6)
    assert torch.allclose(torch.linalg.det(M), torch.ones(4))                                   # right-handed
    assert torch.allclose(x[1], torch.tensor([0.0, 0, 1]), atol=1e-6) and torch.allclose(x[2], torch.tensor([0.0, 0, -1]), atol=1e-6)
    assert torch.allclose(z[1], -torch.tensor([math.cos(0.3), math.sin(0.3), 0]), atol=1e-6)    # top edge of an upward gate: back
    assert torch.allclose(x[0], torch.tensor([math.cos(0.3), math.sin(0.3), 0]), atol=1e-6) and z[0, 2] == 1
    d = 2 * x - 3 * y + 0.5 * z                                                                  # to_gate is the inverse
    got = torch.stack(to_gate(*d.unbind(-1), yaw.cos(), yaw.sin(), tilt.cos(), tilt.sin()), -1)
    assert torch.allclose(got, torch.tensor([2.0, -3, 0.5]).expand(4, 3), atol=1e-5)


def _line(tilts, z=3.5):
    """Gates 12 m apart along x with the given tilts (deg), all at height z, no obstacles."""
    n = len(tilts)
    st = make("sprint", n, obstacles=0.0)
    st.gate_pos[0] = torch.stack((12.0 * torch.arange(n) - 30, torch.zeros(n), torch.full((n,), z)), 1)
    st.gate_yaw[:], st.gate_tilt[0] = 0.0, torch.deg2rad(torch.tensor(tilts, dtype=torch.float32))
    return st


def _check(st, gate, *pts, next_gate=None):
    t = Track(1, "cpu", TrackCfg(layout=st))
    path = st.gate_pos[0, gate] + torch.tensor(pts, dtype=torch.float32)
    out = t.check(path[None], torch.tensor([gate if next_gate is None else next_gate]))
    return "crash" if out["crashed"] else "pass" if out["passed"] else Reason(int(out["reason"])).name if out["missed"] else "none"


def test_horizontal_gate_rules():
    up, down = _line([0, 90, -90, 0]), 2
    assert _check(up, 1, (0, 0, -0.3), (0, 0, 0.3)) == "pass"
    assert _check(up, 1, (-0.3, 0.2, -0.2), (0.3, -0.3, 0.2)) == "pass"                      # slanted, through the opening
    assert _check(up, 1, (0, 0, 0.3), (0, 0, -0.3)) == "BACKWARDS"                           # down through an upward gate
    assert _check(up, 1, (0, 0, 0.3), (0, 0, -0.3), next_gate=2) == "BACKWARDS"              # falling back after passing it
    assert _check(up, 1, (0, 0.86, -0.3), (0, 0.86, 0.3)) == "crash"                         # through a side bar
    assert _check(up, 1, (-0.86, 0, -0.3), (-0.86, 0, 0.3)) == "crash"                       # through the near bar
    assert _check(up, 1, (0, 1.6, -0.3), (0, 1.6, 0.3)) == "MISSED_GATE"                     # up beside it
    assert _check(up, 1, (2.0, 0, -0.3), (2.0, 0, 0.3)) == "MISSED_GATE"                     # up just beyond it
    assert _check(up, 1, (-6, 0, -0.3), (-6, 0, 0.3)) == "none"                              # climbing far before it is fine
    assert _check(up, 1, (0, 0, 2.5), (0.1, 0, 2.5)) == "MISSED_GATE"                        # hanging about above it
    assert _check(up, 1, (-9, 0, 2.5), (-8.9, 0, 2.5)) == "none"                             # high, but far away
    assert _check(up, 1, (-1, 0, 0.3), (1, 0, 0.3)) == "none"                                # level across it, just above
    assert _check(up, down, (0, 0, 0.3), (0, 0, -0.3)) == "pass"
    assert _check(up, down, (0, 0, -0.3), (0, 0, 0.3)) == "BACKWARDS"
    assert _check(up, down, (0, 0, -2.5), (0.1, 0, -2.5)) == "MISSED_GATE"                   # under a gate that is flown downwards
    # upright gates keep their rules: being high above or far to the side before them is no miss
    assert _check(up, 3, (-1, 0, 3.0), (-1, 0.1, 3.0)) == "none" and _check(up, 3, (1, 9, 0), (3, 9, 0)) == "MISSED_GATE"


@pytest.mark.parametrize("tilt", [0.0, 0.6, math.pi / 2, -1.2])
def test_frame_distance_matches_brute_force(tilt):
    cfg = CourseCfg()
    g = torch.linspace(-1, 1, 41)
    a, b = cfg.gate_half, cfg.gate_half + cfg.gate_border
    X, Y, Z = torch.meshgrid(g * cfg.gate_depth / 2, g * b, g * b, indexing="ij")
    keep = torch.maximum(Y.abs(), Z.abs()) >= a
    frame = torch.stack((X[keep], Y[keep], Z[keep]), 1)                                          # solid frame, gate frame
    yaw = torch.tensor(0.4)
    ax = gate_axes(yaw, torch.tensor(tilt))
    world = frame @ torch.stack(ax)                                                             # rows: x, y, z axes
    q = (torch.rand(400, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1) * 1.5
    brute = torch.cdist(q, world).amin(1)
    loc = to_gate(*q.unbind(-1), yaw.cos(), yaw.sin(), math.cos(tilt), math.sin(tilt))
    exact = Course(1, "cpu")._ring_dist2(*loc).sqrt()
    assert (exact <= brute + 1e-4).all() and (brute - exact).max() < 0.06                      # grid spacing 0.048


def test_observed_corners_follow_the_tilt():
    st = _line([0, 90, -45, 0])
    env = RaceEnv(1, "cpu", EnvCfg(push_prob=0.0), TrackCfg(layout=st), auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    zero = torch.zeros(1)
    env.sim.reset(torch.ones(1, dtype=torch.bool), torch.tensor([[-20.0, 1.0, 2.0]]), torch.zeros(1, 3), quat_from_euler(zero, zero, zero))
    env.next_gate[:] = 1
    obs, _ = env.observe()
    corners = obs[0, 38:62].view(8, 3) * 10 + torch.tensor([-20.0, 1.0, 2.0])                  # body = world for a level drone at yaw 0
    k = env.course.cfg.gate_half
    for j, gate in enumerate((1, 2)):
        _, y, z = gate_axes(st.gate_yaw[0, gate], st.gate_tilt[0, gate])
        want = torch.stack([st.gate_pos[0, gate] + a * y + b * z for a, b in ((k, k), (-k, k), (-k, -k), (k, -k))])
        assert torch.allclose(corners[4 * j:4 * j + 4], want, atol=1e-4)
    assert (corners[:4, 2] - 3.5).abs().max() < 1e-4                                            # horizontal: all four at its height
    assert env.obs_dim == RaceEnv(1, "cpu", course_cfg=TrackCfg()).obs_dim                      # no new inputs


def _two(tilt0, pos0=(8.0, 0, 4.0)):
    return CourseState(gate_pos=torch.tensor([[pos0, (300.0, 0, 2)]]), gate_yaw=torch.zeros(1, 2), gate_tilt=torch.tensor([[tilt0, 0.0]]),
                       cyl_xy=torch.zeros(1, 4, 2), cyl_r=torch.ones(1, 4), cyl_h=torch.ones(1, 4), cyl_on=torch.zeros(1, 4, dtype=torch.bool),
                       box_pos=torch.zeros(1, 2, 3), box_half=torch.ones(1, 2, 3), box_yaw=torch.zeros(1, 2), box_on=torch.zeros(1, 2, dtype=torch.bool),
                       start_pos=torch.zeros(1, 3), start_yaw=torch.zeros(1))


def test_render_turns_with_the_gate():
    """A horizontal gate seen from 3 m below looks exactly like an upright one seen from 3 m in front (same up direction)."""
    r = Renderer(CourseCfg(), 64, 64, 90, "cpu")
    zero = torch.zeros(1)
    _, d_up = r.render(_two(math.pi / 2), torch.tensor([[8.0, 0, 1.0]]), quat_from_euler(zero, -torch.full((1,), math.pi / 2), zero))
    _, d_fr = r.render(_two(0.0), torch.tensor([[5.0, 0, 4.0]]), quat_from_euler(zero, zero, zero))
    gate = d_fr[0] < 3.5
    assert gate.sum() > 100 and torch.equal(gate, d_up[0] < 3.5)
    assert (d_up[0][gate] - d_fr[0][gate]).abs().max() < 1e-4


def test_sign_lies_beyond_a_steep_upward_gate():
    st = _line([0, 90, -90, 0])
    r = Renderer(TrackCfg(marks=True), 101, 101, 90, "cpu")
    zero = torch.zeros(1)
    f, out = 50.5, CourseCfg().gate_half + CourseCfg().gate_border + SIGN_HALF
    def seen(gate, below):                      # depth straight ahead and SIGN centre's pixel on both sides along the course
        z = -3.0 if below else 3.0
        pitch = torch.full((1,), -math.pi / 2 if below else math.pi / 2)
        _, d = r.render(st, (st.gate_pos[0, gate] + torch.tensor([0, 0, z]))[None], quat_from_euler(zero, pitch, zero))
        k = round(out / 2.95 * f)
        return d[0, 50 + k, 50], d[0, 50 - k, 50]                  # image down / up
    far, near = seen(1, True)                   # camera up = back along the course, so the far side is at the bottom
    assert abs(far - 2.95) < 0.01 and near > 3.5
    far, near = seen(2, False)                  # looking down at a diving gate: camera up = forward, far side at the top
    assert abs(near - 2.95) < 0.01 and far > 3.5


def test_random_tilted_courses():
    cfg = TrackCfg(tilt_share=0.5)
    t = Track(400, "cpu", cfg, seed=2)
    st = t.sample(torch.ones(400))
    k = torch.arange(st.gate_tilt.shape[1])[None]
    inner = (k > 0) & (k < st.n_gates[:, None] - 1)
    tilted = st.gate_tilt != 0
    assert not (tilted & ~inner).any()
    assert 0.45 < tilted.sum() / inner.sum() < 0.55
    a = st.gate_tilt[tilted].abs()
    assert (a >= math.radians(30) - 1e-5).all() and (a <= math.pi / 2 + 1e-6).all() and ((a - math.pi / 2).abs() < 1e-6).float().mean() > 0.4
    assert (st.gate_tilt[tilted] > 0).float().mean().sub(0.5).abs() < 0.08
    lo, hi = gate_z_range(cfg, st.gate_tilt)
    on = k < st.n_gates[:, None]
    z = st.gate_pos[..., 2]
    assert ((z >= lo - 1e-4) & (z <= hi + 1e-4) | ~on).all()
    assert all(problems(st, cfg, i) == [] for i in range(60))
    assert not t.sample(torch.zeros(50)).gate_tilt.any()                                        # the share grows with difficulty
    env = RaceEnv(8, "cpu", course_cfg=cfg)
    assert env.obs_dim == RaceEnv(8, "cpu", course_cfg=TrackCfg()).obs_dim


def test_course_files_with_tilt(tmp_path):
    st = make("loop", obstacles=1.0)
    save(st, tmp_path / "loop.json", "loop")
    back = load(tmp_path / "loop.json")
    assert torch.allclose(back.gate_tilt, st.gate_tilt, atol=1e-3)
    save(make("slalom"), tmp_path / "flat.json", "flat")
    assert "gate_tilt" not in json.load(open(tmp_path / "flat.json")) and not load(tmp_path / "flat.json").gate_tilt.any()

    def broken(change):
        s = make("loop", obstacles=0.0)
        change(s)
        return "; ".join(problems(s))
    assert "finish must be upright" in broken(lambda s: s.gate_tilt[0].__setitem__(7, 1.0))
    assert "first gate" in broken(lambda s: s.gate_tilt[0].__setitem__(0, -1.0))
    assert "allowed -90 to 90" in broken(lambda s: s.gate_tilt[0].__setitem__(1, 2.0))
    assert "for its tilt of 90 deg" in broken(lambda s: s.gate_pos[0, 1].__setitem__(2, 2.0))     # no room to pull up underneath
    assert "for its tilt of -90 deg" in broken(lambda s: s.gate_pos[0, 2].__setitem__(2, 6.0))    # no room to dive in from above
    assert broken(lambda s: (s.gate_tilt[0].__setitem__(3, 0.4), s.gate_pos[0, 3].__setitem__(2, 1.9))) == ""   # 23 deg at 1.9 m


def test_obstacles_keep_clear_of_tilted_gates():
    cfg = TrackCfg(tilt_share=1.0)
    st = Track(200, "cpu", cfg, seed=4).sample(torch.ones(200))
    bad = [p for i in range(200) for p in problems(st, cfg, i)]
    assert bad == []
    near = 0
    for i in range(200):
        for kind in ("cyl", "box"):
            xy = st.cyl_xy[i] if kind == "cyl" else st.box_pos[i, :, :2]
            on = st.cyl_on[i] if kind == "cyl" else st.box_on[i]
            rel = xy[on][:, None] - st.gate_pos[i, None, :, :2]
            c, s = st.gate_yaw[i].cos(), st.gate_yaw[i].sin()
            gx, gy = rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s
            near += int(((gx.abs() < 4.5) & (gy.abs() < 1.2) & (st.gate_tilt[i].abs() > 1.5)).sum())
    assert near == 0


def test_scripted_pilot_flies_tilted_gates():
    for shape in ("chimney", "loop"):
        pilot = Pilot(v_max=10)
        r = evaluate(pilot, 1, 0.0, "cpu", course_cfg=TrackCfg(layout=make(shape, obstacles=0.0)))
        assert r["success_rate"] == 1.0 and pilot.peak[0, 0] < 5.0, (shape, r)


def test_map_marks_up_and_down():
    from dronerl.video import _Map
    from PIL import ImageFont
    st = _line([0, 90, -90, 0])
    m = _Map(st, TrackCfg(), st.gate_pos[0] + torch.tensor([0.0, 4, 0]), 600, 400, ImageFont.load_default(20))   # flight off the gates
    img = m.base
    px = lambda g, dx=0.0: img.getpixel(tuple(int(v) for v in m.px(float(st.gate_pos[0, g, 0]) + dx, float(st.gate_pos[0, g, 1]))))
    assert min(px(1)) > 200 and min(px(2)) > 200                                                 # white triangle in steep gates
    assert min(px(3, -0.6)) < 200                                                                # none on the upright finish
