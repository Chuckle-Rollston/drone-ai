"""Live flying on dive courses: flat gates keep their pitch through the course arrays, course files, the live environment, the FPV
picture and recorded flights (before, courses.to_arrays/from_arrays dropped gate_pitch and the flat gates became upright).
Expected values come from hand geometry: -pi/2 for the flat gates, the plane crossing of a falling drone, pinhole projection."""
import math
import os

import numpy as np
import pytest
import torch

from dronerl import divecourses as dc
from dronerl.courses import from_arrays, read_file, to_arrays, write_file
from dronerl.flights import load_flight, make_env, save_flight
from dronerl.live import ENDED, FLYING, LiveFlight, Pacer, PolicyPilot
from dronerl.radio import Profile, raw_for
from dronerl.track import Track, TrackCfg

ROOT = os.path.join(os.path.dirname(__file__), "..")
FLAT = np.float32(-math.pi / 2)


def course(gates, pitch, start=(0.0, 0.0, 2.0), start_yaw=0.0, yaw=None):
    """A to_arrays() dict by hand: no obstacles."""
    n = len(gates)
    c = dict(name="hand", marks=False, start_pos=np.array(start, np.float32), start_yaw=np.float32(start_yaw),
             gate_pos=np.array(gates, np.float32), gate_yaw=np.array(yaw or [0.0] * n, np.float32),
             cylinders=np.full((2 * n, 4), np.nan, np.float32), boxes=np.full((n, 7), np.nan, np.float32))
    if any(pitch):
        c.update(gate_pitch=np.array(pitch, np.float32), gate_roll=np.zeros(n, np.float32))
    return c


# ------------------------------------------------------------------ arrays, files, flights
def test_practice_course_round_trip_keeps_flat_gates():
    c = dc.practice(2.0)
    np.testing.assert_array_equal(c["gate_pitch"], [0, 0, FLAT, FLAT, FLAT, 0, 0])
    st = from_arrays([c])
    np.testing.assert_array_equal(st.gate_pitch[0].numpy(), [0, 0, FLAT, FLAT, FLAT, 0, 0])
    np.testing.assert_array_equal(st.gate_roll[0].numpy(), np.zeros(7))
    back = to_arrays(st, 0, name=c["name"])
    for k in ("gate_pos", "gate_yaw", "gate_pitch", "gate_roll", "start_pos"):
        np.testing.assert_array_equal(back[k], c[k])
    # flat gates 2 m apart on one vertical line, 0.86 + 1.01 m from gate 1 (coursegen geometry, by hand: 0.76 + 0.1; 0.05 + 0.96)
    g = c["gate_pos"]
    np.testing.assert_allclose(g[2:5, 2], g[1, 2] - 0.86 - np.array([0.0, 2.0, 4.0]), atol=1e-5)
    np.testing.assert_allclose(g[2:5, 0], g[1, 0] + 1.01, atol=1e-5)


def test_dive_set_course_round_trip_keeps_pitch():
    S = dc.load_set(os.path.join(ROOT, dc.SET_PATH))
    for k in (0, 7, 300):
        c = to_arrays(S, k)
        n = int(S.n_gates[k])
        st = from_arrays([c])
        np.testing.assert_array_equal(st.gate_pitch[0].numpy(), S.gate_pitch[k, :n].numpy())
        assert (np.abs(st.gate_pitch[0].numpy()) > 1.5).sum() == 3                      # three flat gates per dive
        # obstacles keep their legs (5 cylinder and 2 box slots per leg here)
        assert c["leg_cyl"] == 5 and c["leg_box"] == 2
        np.testing.assert_array_equal(st.cyl_on[0].numpy(), S.cyl_on[k, :5 * n].numpy())
        np.testing.assert_array_equal(st.cyl_xy[0][st.cyl_on[0]].numpy(), S.cyl_xy[k, :5 * n][S.cyl_on[k, :5 * n]].numpy())
        np.testing.assert_array_equal(st.box_on[0].numpy(), S.box_on[k, :2 * n].numpy())


def test_upright_courses_unchanged():
    st = Track(2, "cpu", TrackCfg(fixed_gates=6), seed=3).sample(torch.tensor([1.0, 1.0]))
    for i in range(2):
        c = to_arrays(st, i)
        assert "gate_pitch" not in c and "gate_roll" not in c and "leg_cyl" not in c
        back = from_arrays([c])
        n = int(st.n_gates[i])
        for k in ("gate_pos", "gate_yaw", "gate_pitch", "gate_roll"):                     # bit for bit, as before
            assert torch.equal(getattr(back, k)[0, :n], getattr(st, k)[i, :n]), k
        for k in ("start_pos", "start_yaw"):
            assert torch.equal(getattr(back, k)[0], getattr(st, k)[i]), k
        assert torch.equal(back.cyl_on[0], st.cyl_on[i, :2 * n]) and torch.equal(back.box_on[0], st.box_on[i, :n])
        for k, on in (("cyl_xy", "cyl_on"), ("cyl_r", "cyl_on"), ("cyl_h", "cyl_on"), ("box_pos", "box_on"), ("box_half", "box_on")):
            m = getattr(back, on)[0]
            assert torch.equal(getattr(back, k)[0][m], getattr(st, k)[i, :len(m)][m]), k


def test_course_file_keeps_pitch(tmp_path):
    c = dc.practice(1.0)
    path = str(tmp_path / "dive.json")
    write_file(c, path)
    r = read_file(path)
    np.testing.assert_allclose(r["gate_pitch"], [0, 0, -math.pi / 2, -math.pi / 2, -math.pi / 2, 0, 0], atol=1e-6)
    assert float((from_arrays([r]).gate_pitch[0, 2:5] + math.pi / 2).abs().max()) < 1e-6
    up = course([(8, 0, 2), (20, 0, 2)], [0, 0])
    write_file(up, str(tmp_path / "up.json"))
    assert "gate_pitch" not in open(tmp_path / "up.json").read()                          # upright files as before


# ------------------------------------------------------------------ the live environment
def fall_through(c, seconds=1.2):
    """Arm, take off at hover, then throttle to idle: the drone falls from its start. Returns the LiveFlight and z per step."""
    prof = Profile()
    lv = LiveFlight(c, prof, keep_obs=False)
    lv.tick(raw_for(prof, {"throttle": -1.0}, 8, arm=True))
    lv.tick(raw_for(prof, {"throttle": 0.6}, 8, arm=True))
    assert lv.phase == FLYING
    zs, gates = [], []
    for _ in range(int(seconds / 0.01)):
        zs.append(float(lv.env.sim.pos[0, 2]))
        lv.tick(raw_for(prof, {"throttle": -1.0}, 8, arm=True))
        gates.append(lv.gates)
        if lv.phase == ENDED:
            break
    return lv, np.array(zs), np.array(gates)


def test_falling_through_a_flat_gate_is_a_pass():
    # a flat gate at 3 m right under the start (pitch -90 deg: passed going down), the next one far away
    c = course([(0, 0, 3.0), (0, 30, 3.0)], [-math.pi / 2, 0.0], start=(0.0, 0.0, 4.5), yaw=[0.0, math.pi / 2])
    lv, z, gates = fall_through(c)
    assert lv.env.course.tilted and gates.max() == 1
    k = int(np.argmax(gates >= 1))
    after = z[k + 1] if k + 1 < len(z) else float(lv.env.sim.pos[0, 2])
    # the pass is counted in the step that takes the drone's centre down through the gate's plane z = 3
    assert z[k] > 3.0 >= after
    assert lv.outcome in (None, "HIT_GROUND") and lv.outcome != "HIT_GATE"


def test_same_fall_with_the_gate_upright_is_no_pass():
    # what the old from_arrays made of it: the same gate standing upright, its top bar (3.76 .. 3.96 m) in the way
    c = course([(0, 0, 3.0), (0, 30, 3.0)], [0.0, 0.0], start=(0.0, 0.0, 4.5), yaw=[0.0, math.pi / 2])
    lv, z, gates = fall_through(c)
    assert gates.max() == 0
    assert lv.outcome == "HIT_GATE"
    # it hits the top bar, whose top is at 3 + 0.76 + 0.20 = 3.96 m: the drone sphere (0.17 m) touches it with its centre at 4.13 m
    z_end = float(lv.final_state[2])
    assert 4.13 - 0.15 < z_end <= 4.13 + 1e-3


def test_scripted_dive_through_the_practice_course():
    lv = LiveFlight(dc.practice(2.0), Profile())
    joy = PolicyPilot(lv, dc.ScriptedDive())
    for _ in range(2000):
        lv.tick(joy.read())
        if lv.phase == ENDED:
            break
    assert lv.outcome == "success" and lv.gates == 7
    # through the three flat gates the drone flies down: vertical speed below -1 m/s at each crossing
    f = lv.flight()
    for g in (3, 4, 5):
        t = int(np.argmax(f.next_gate >= g))
        assert f.vel[t - 1, 2] < -1.0


def test_recorded_dive_flight_reloads_with_flat_gates(tmp_path):
    lv = LiveFlight(dc.practice(2.0), Profile())
    joy = PolicyPilot(lv, dc.ScriptedDive())
    for _ in range(400):
        lv.tick(joy.read())
    lv._end("stopped")
    path = str(tmp_path / "f.npz")
    save_flight(path, lv.flight())
    g = load_flight(path)
    np.testing.assert_array_equal(g.course["gate_pitch"], [0, 0, FLAT, FLAT, FLAT, 0, 0])
    env = make_env([g])
    np.testing.assert_array_equal(env.course.state.gate_pitch[0].numpy(), [0, 0, FLAT, FLAT, FLAT, 0, 0])
    assert env.course.tilted and env.course.dive


def test_set_course_starts_before_the_dive():
    S = dc.load_set(os.path.join(ROOT, dc.SET_PATH))
    for k in range(40):
        c = dc.set_course(S, k, lead=17.0)
        n = len(c["gate_yaw"])
        j = int(np.argmax(np.abs(c["gate_pitch"]) > 1.5)) - 1                         # gate 1 of the dive
        line = np.concatenate([c["start_pos"][None], c["gate_pos"][:j + 1]])
        dist = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        whole = n == int(S.n_gates[k])
        if not whole:
            assert abs(dist - 17.0) < 1e-3                                              # on the course line, 17 m before gate 1
            # the gates from the dive on are those of the original course
            np.testing.assert_array_equal(c["gate_pos"][j:], S.gate_pos[k, int(S.n_gates[k]) - n + j:int(S.n_gates[k])].numpy())
        else:
            assert dist <= 22.0 + 1e-3
        # no obstacle within 3 m of the start (plan view, surface)
        cy = c["cylinders"][~np.isnan(c["cylinders"]).any(1)]
        if not whole and len(cy):
            assert (np.linalg.norm(cy[:, :2] - c["start_pos"][:2], axis=1) - cy[:, 2]).min() > 3.0


# ------------------------------------------------------------------ the FPV picture
def extent_rows(img, ref):
    rows = np.nonzero((np.abs(img.astype(int) - ref.astype(int)).sum(-1) > 30).any(1))[0]
    return (rows.max() - rows.min() + 1) if len(rows) else 0


def test_fpv_picture_draws_flat_gates_flat():
    from dronerl.fpv import draw, make_renderer
    W, H, fov = 320, 240, 90.0
    f = 0.5 * W / math.tan(math.radians(fov) / 2)
    cam = np.array([-6.0, 0.0, 3.5], np.float32)
    level = np.array([1.0, 0.0, 0.0, 0.0], np.float32)

    def picture(pitch, z=3.0):
        c = course([(0, 0, z), (0, 40, 3.0)], [pitch, 0.0], start=tuple(cam))
        state, rend = make_renderer(c, W, H, fov, compile=False)
        return draw(state, rend, cam, level, 0.0)
    empty = picture(0.0, z=-500.0)
    up, flat = picture(0.0), picture(-math.pi / 2)
    # pinhole extents (rows): upright frame from 2.04 to 3.96 m at its front face 5.95 m away; flat frame seen from 0.5 m above,
    # its near edge (x = -0.96) and far edge (x = +0.96) with its 0.1 m depth
    up_rows = f * (0.46 / 5.95 + 1.46 / 5.95)
    flat_rows = f * (0.55 / 5.04 - 0.45 / 6.96)
    assert abs(extent_rows(up, empty) - up_rows) <= 3
    assert abs(extent_rows(flat, empty) - flat_rows) <= 3
    assert extent_rows(up, empty) > 3 * extent_rows(flat, empty)


def test_pacer_keeps_real_time_with_slow_frames():
    """Steps run per loop pass when each frame costs 16.7 ms (a 60 Hz present): over 10 s of fake wall clock, 1000 steps."""
    p, t, steps = Pacer(0.01, 0.0), 0.0, 0
    while t < 10.0:
        steps += p.due(t)
        t += 0.0167
    assert abs(steps - 1000) <= 2 and p.dropped == 0


def test_dive_view_cost_looks_at_the_exit_gate():
    """k_view_dive: on a dive leg, the reward drops by k_view_dive * clamp(1 - cos(angle camera axis -> exit gate) / cos 40, 0, 1.5),
    computed here by hand with numpy from the state after the step; zero difference when the exit gate is in the cone."""
    from dronerl.env import EnvCfg, RaceEnv
    c = dc.practice(2.0)
    lay = from_arrays([c])
    gate5 = c["gate_pos"][5].astype(np.float64)
    out = []
    for pitch_deg in (0.0, 120.0):                       # level (camera 45 deg up: gate 5 far below) / nose down 120 deg
        r = []
        for k in (0.0, 1.0):
            env = RaceEnv(1, "cpu", EnvCfg(k_view_dive=k, push_prob=0.0), TrackCfg(layout=lay), seed=0, auto_reset=False)
            env.fixed_difficulty = 0.0
            env.reset_mask(torch.ones(1, dtype=torch.bool))
            st = env.sim.get_state().clone()
            names = dict(env.sim.state_layout())
            off = 0
            for name, w in env.sim.state_layout():
                if name == "pos":
                    st[0, off:off + 3] = torch.tensor([c["gate_pos"][2][0] - 0.3, 0.0, c["gate_pos"][2][2] + 0.8])
                if name == "quat":
                    h = math.radians(pitch_deg) / 2           # +pitch about body y = nose down (FLU, y left)
                    st[0, off:off + 4] = torch.tensor([math.cos(h), 0.0, math.sin(h), 0.0])
                if name in ("vel", "omega"):
                    st[0, off:off + w] = 0.0
                off += w
            env.sim.set_state(torch.ones(1, dtype=torch.bool), st)
            env.next_gate = torch.tensor([2])                 # flying to the first flat gate: a dive leg
            _, _, rew, _, _, _ = env.step(torch.tensor([[float(env.sim.hover_action()[0]), 0.0, 0.0, 0.0]]))
            r.append(float(rew[0]))
            q = env.sim.quat[0].double().numpy()
            p = env.sim.pos[0].double().numpy()
        w_, x, y, z = q
        Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                       [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                       [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
        axis = Rm @ np.array([math.cos(math.radians(45)), 0, math.sin(math.radians(45))])
        d = gate5 - p
        expect = min(max(1 - (axis @ d / np.linalg.norm(d)) / math.cos(math.radians(40)), 0.0), 1.5)
        out.append((r[0] - r[1], expect))
    for got, expect in out:
        assert abs(got - expect) < 1e-4
    assert out[0][1] > 0.5 and out[1][1] == 0.0              # level: gate 5 out of view; nose down 120 deg (camera 75 deg down): in view
