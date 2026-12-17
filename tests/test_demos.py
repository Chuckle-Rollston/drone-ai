"""Demonstration files: round trip, validation, reconstruction of the teacher's observations, CSV import (CPU, no checkpoint needed)."""
import dataclasses
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.demos import (KEYS, STATE, Demo, DemoError, _relative_rotvec, course_from_env, from_csv, load_demo, load_folder,
                           save_demo, to_observations, validate)
from dronerl.env import HIST, RaceEnv
from dronerl.mathutils import quat_rotate_inv

MOTOR = slice(18, 22)
HISTORY = slice(22, 22 + 4 * HIST)


def fly(level, n=24, seed=3):
    """Flies a hand-written gate chaser in the real env. Returns per flight the demo, the env's observations and gates passed."""
    env = RaceEnv(n, "cpu", seed=seed, auto_reset=False)
    env.fixed_difficulty = level
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    obs, _ = env.observe()
    log = {k: [] for k in ("obs", *STATE)}
    live, length, gates = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    for _ in range(env.cfg.max_steps):
        s = env.sim
        target = env._targets()[0][torch.arange(n), env.next_gate]
        d = target - s.pos
        want = d / d.norm(dim=1, keepdim=True) * 5
        want = torch.where((env.next_gate == 2)[:, None], torch.zeros_like(want), want)     # brake after gate 2
        acc = 2.5 * (want - s.vel) + torch.tensor([0, 0, 9.81])
        up = quat_rotate_inv(s.quat, acc / acc.norm(dim=1, keepdim=True))
        thrust = (s.hover_action() + 1) * acc.norm(dim=1) / 9.81 - 1
        a = torch.stack([thrust, -up[:, 1] * 0.7, up[:, 0] * 0.7, torch.zeros(n)], 1) + 0.1 * torch.randn(n, 4, generator=g)
        a = a.clamp(-1, 1)
        for k, v in zip(log, (obs, s.pos, s.quat, s.vel, s.omega, a)):
            log[k].append(v)
        obs, _, _, done, _, _ = env.step(a)
        length += live
        gates = torch.where(live, env.next_gate, gates)
        live = live & ~done
        if not live.any():
            break
    log = {k: torch.stack(v, 1) for k, v in log.items()}
    res = []
    for i in range(n):
        T = int(length[i])
        if T >= 20:
            d = Demo(**{k: log[k][i, :T].numpy() for k in STATE}, **course_from_env(env, i), source="policy", level=level, info={"env": i})
            res.append((d, log["obs"][i, :T], int(gates[i])))
    return res


@pytest.fixture(scope="module")
def easy():
    return fly(0.0)


@pytest.fixture(scope="module")
def hard():
    return fly(1.0)


# ---------------------------------------------------------------- files
def test_round_trip(tmp_path, hard):
    d = hard[0][0]
    save_demo(tmp_path / "a.npz", d)
    r = load_demo(tmp_path / "a.npz")
    for f in dataclasses.fields(Demo):
        x, y = getattr(d, f.name), getattr(r, f.name)
        if isinstance(x, np.ndarray):       # quaternions are renormalised, everything else is stored as is
            np.testing.assert_allclose(x, y, atol=2e-7 if f.name == "quat" else 0, rtol=0)
        else:
            assert x == y
    assert r.source == "policy"
    assert os.listdir(tmp_path) == ["a.npz"]


def test_unknown_level_survives(tmp_path, hard):
    save_demo(tmp_path / "a.npz", dataclasses.replace(hard[0][0], level=math.nan, source="human"))
    r = load_demo(tmp_path / "a.npz")
    assert math.isnan(r.level) and r.source == "human"


def scaled(k, f):
    return lambda d: dataclasses.replace(d, **{k: getattr(d, k) * f})


def with_value(k, idx, v):
    def f(d):
        x = getattr(d, k).copy()
        x[idx] = v
        return dataclasses.replace(d, **{k: x})
    return f


@pytest.mark.parametrize("change, message", [
    (lambda d: dataclasses.replace(d, source="robot"), "source must be one of"),
    (lambda d: dataclasses.replace(d, vel=d.vel[:-1]), "vel has .* samples but pos has"),
    (lambda d: dataclasses.replace(d, pos=d.pos[:, :2]), "pos has shape .* expected"),
    (lambda d: dataclasses.replace(d, gate_yaw=d.gate_yaw[:1]), "gate_yaw has shape"),
    (lambda d: dataclasses.replace(d, **{k: getattr(d, k)[:5] for k in STATE}), "only 5 samples"),
    (with_value("omega", (7, 1), math.nan), r"omega contains NaN or infinity, first at index \(7, 1\)"),
    (with_value("action", (3, 0), 1.5), r"action must lie in \[-1,1\]"),
    (scaled("quat", 1.1), "not a unit quaternion"),
    (scaled("vel", 3.6), "vel disagrees"),                                   # km/h
    (scaled("omega", 180 / math.pi), "omega disagrees"),                     # deg/s
    (scaled("action", np.array([1, 1, -1, 1])), "pitch command and measured pitch rate are anti-correlated"),
    (scaled("gate_pos", 100), "gate lies outside the arena"),
    (lambda d: dataclasses.replace(d, cylinders=np.ones((5, 4))), "5 cylinders, at most 4"),
    (lambda d: dataclasses.replace(d, cylinders=np.array([[10, 0, -0.2, 3.0]])), "size that is not positive"),
    (lambda d: dataclasses.replace(d, boxes=np.array([[10, 0, 1, 0.2, 0.2, 1, math.nan]])), "empty slot"),
    (lambda d: dataclasses.replace(d, level=2.0), "level must be"),
])
def test_validation_errors(hard, change, message):
    with pytest.raises(DemoError, match="flight7: .*" + message):
        validate(change(hard[0][0]), "flight7")


def rewrite(path, out, drop=(), **new):
    with np.load(path) as z:
        f = {k: z[k] for k in z.files if k not in drop}
    np.savez(out, **{**f, **new})


@pytest.mark.parametrize("drop, new, message", [
    (("source",), {}, r"missing \['source'\]"),
    ((), dict(motor=np.zeros(3)), r"unknown keys \['motor'\]"),
    ((), dict(version=99), "format version 99"),
    ((), dict(rate_hz=50.0), "sampled at 50.0 Hz"),
    ((), dict(info="{"), "info must be JSON"),
    ((), dict(pos=np.array(["x"])), "pos is not numeric"),
])
def test_file_errors(tmp_path, hard, drop, new, message):
    save_demo(tmp_path / "a.npz", hard[0][0])
    with np.load(tmp_path / "a.npz") as z:
        assert set(z.files) == KEYS
    rewrite(tmp_path / "a.npz", tmp_path / "b.npz", drop, **new)
    with pytest.raises(DemoError, match="b.npz: .*" + message):
        load_demo(tmp_path / "b.npz")


def test_folder_reports_every_bad_file(tmp_path, hard):
    with pytest.raises(DemoError, match="no .npz files"):
        load_folder(tmp_path)
    save_demo(tmp_path / "good.npz", hard[0][0])
    (tmp_path / "junk.npz").write_bytes(b"not a zip")
    rewrite(tmp_path / "good.npz", tmp_path / "old.npz", version=0)
    with pytest.raises(DemoError, match=r"(?s)2 of 3 files.*junk.npz.*old.npz"):
        load_folder(tmp_path)


# ---------------------------------------------------------------- observations
def test_observations_exact_for_nominal_vehicle(easy):
    """Level 0 has no randomisation, wind or noise, so the replay runs the very equations that made the recording. Only the
    renormalisation of the quaternions (1e-7) remains, which the rate controller cannot amplify noticeably."""
    flights = to_observations([d for d, _, _ in easy])
    assert any(g == 2 for _, _, g in easy)                  # gate switching is exercised
    for (d, obs, _), r in zip(easy, flights):
        assert r.obs.shape == obs.shape
        torch.testing.assert_close(r.obs, obs, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(r.action.numpy(), d.action)


def test_observations_randomised_vehicle(hard):
    """Level 1: everything in the log is reproduced to rounding. Only what the log lacks may differ:
    - history entries older than the first sample: the hover command of this vehicle against the nominal one. Mass (+-10 %), thrust
      coefficient (+-12 %) and battery change the hover thrust fraction by less than a third of about 0.16, i.e. 0.1 in action units;
    - motor speeds: the latency is wrong by up to 10 ms and the lag by up to 9 ms, so a full-range throttle step is misplaced by up
      to about half the range for some samples, while the mean error must stay small (3 % measured with the trained teacher)."""
    flights = to_observations([d for d, _, _ in hard])
    assert any(g >= 1 for _, _, g in hard)
    motor = []
    for (_, obs, _), r in zip(hard, flights):
        assert r.obs.shape == obs.shape                     # crashes and misses end the flight at the same sample
        e = (r.obs - obs).abs()
        motor.append(e[:, MOTOR])
        assert e[HIST:, HISTORY].max() == 0 and e[:HIST, HISTORY].max() < 0.1
        e[:, MOTOR] = e[:, HISTORY] = 0
        assert e.max() < 1e-5
    motor = torch.cat(motor)
    assert motor.max() < 0.5 and motor.mean() < 0.05


def test_flights_of_different_length_do_not_interact(hard):
    demos = [d for d, _, _ in hard[:6]]
    together = to_observations(demos, batch=4)
    for d, r in zip(demos, together):
        alone = to_observations([d])[0]
        torch.testing.assert_close(r.obs, alone.obs, atol=1e-5, rtol=0)
        assert (r.gates, r.outcome) == (alone.gates, alone.outcome)


def test_flight_is_cut_at_a_crash(easy):
    d, obs, _ = next(x for x in easy if x[2] == 2)
    t = len(d) // 4
    wall = np.array([[*d.pos[t, :2], 0.2, 5.0]])            # a cylinder across the recorded path
    r = to_observations([dataclasses.replace(d, cylinders=wall)])[0]
    assert r.outcome == "HIT_CYLINDER" and not r.complete and 0 < len(r.obs) <= t


# ---------------------------------------------------------------- CSV
COURSE = dict(gate_pos=[[8, 0, 1.5], [22, 1, 1.5]], gate_yaw=[0.0, 0.1], cylinders=[None, [15, 2, 0.2, 3.0]])


def motion(t):
    """Smooth analytic flight: position, velocity, attitude by a constant body rate, sticks."""
    pos = np.stack([4 * t, 0.5 * np.sin(2 * t), 1.5 + 0.3 * np.sin(3 * t)], 1)
    vel = np.stack([4 + 0 * t, np.cos(2 * t), 0.9 * np.cos(3 * t)], 1)
    w = np.array([0.6, -0.8, 1.0])
    r = w * t[:, None] / 2
    a = np.linalg.norm(r, axis=1, keepdims=True)
    quat = np.concatenate([np.cos(a), r * np.sinc(a / np.pi)], 1)
    sticks = np.stack([np.sin(t), 0.05 + 0 * t, -0.07 + 0 * t, np.where(t < 1.0, 0.1, 0.2)], 1)
    return pos, vel, quat, np.broadcast_to(w, pos.shape), sticks


def write_csv(path, t, extra=False, offset=0.0, drop=None):
    pos, vel, quat, omega, sticks = motion(t)
    cols = "t,x,y,z,qw,qx,qy,qz,thrust,roll,pitch,yaw".split(",") + ("vx,vy,vz,wx,wy,wz".split(",") if extra else [])
    data = np.concatenate([t[:, None] + offset, pos, quat, sticks] + ([vel, omega] if extra else []), 1)
    keep = [i for i, c in enumerate(cols) if c != drop]
    np.savetxt(path, data[:, keep], delimiter=",", header=",".join(cols[i] for i in keep), comments="", fmt="%.9f")


@pytest.mark.parametrize("rate, extra", [(30, False), (50, False), (50, True), (100, False), (250, False), (240, True)])
def test_csv_resampling(tmp_path, rate, extra):
    """Errors are bounded by the interpolation order: central differences over 2h err by h^2/6 |x'''| (|x'''| <= 8.1 m/s^3 here: 1.5 mm/s at
    30 Hz), one-sided ends by h/2 |x''| (<= 2.7 m/s^2: 0.045 m/s), and Hermite turns those into less than h/4 times as much in position."""
    t = np.arange(0, 2.0 + 1e-9, 1 / rate)
    write_csv(tmp_path / "f.csv", t, extra, offset=123.4)
    d = from_csv(tmp_path / "f.csv", COURSE, "human")
    grid = np.arange(len(d)) / 100
    assert len(d) == int(t[-1] * 100 + 1e-6) + 1
    pos, vel, quat, omega, _ = motion(grid)
    np.testing.assert_allclose(d.pos, pos, atol=5e-4)
    np.testing.assert_allclose(d.vel[4:-4], vel[4:-4], atol=0.02)
    np.testing.assert_allclose(d.vel, vel, atol=0.06)
    assert np.linalg.norm(_relative_rotvec(quat, d.quat.astype(float)), axis=1).max() < 1e-4
    np.testing.assert_allclose(d.omega, omega, atol=2e-3)
    assert d.source == "human" and d.cylinders.shape == (2, 4) and np.isnan(d.cylinders[0]).all()


def test_csv_sticks_are_held_not_interpolated(tmp_path):
    t = np.arange(0, 2.0, 0.04)
    write_csv(tmp_path / "f.csv", t)
    d = from_csv(tmp_path / "f.csv", COURSE, "human", rate_gain=(1, 1, -1))
    np.testing.assert_allclose(d.action[:4, 0], 0, atol=1e-7)           # the command of t = 0 until the next row
    np.testing.assert_allclose(d.action[4:8, 0], np.sin(0.04), atol=1e-7)
    assert set(np.round(d.action[:, 3], 6)) == {np.float32(-0.1), np.float32(-0.2)}
    assert d.action[99, 3] == np.float32(-0.1) and d.action[100, 3] == np.float32(-0.2)


def test_csv_uneven_rate_and_quaternion_sign(tmp_path):
    rng = np.random.default_rng(0)
    t = np.concatenate([[0], np.cumsum(rng.uniform(0.005, 0.03, 120))])
    write_csv(tmp_path / "f.csv", t)
    lines = (tmp_path / "f.csv").read_text().splitlines()
    row = [float(x) for x in lines[40].split(",")]
    row[4:8] = [-x for x in row[4:8]]                                     # q and -q are the same attitude
    lines[40] = ",".join(map(repr, row))
    (tmp_path / "f.csv").write_text("\n".join(lines))
    d = from_csv(tmp_path / "f.csv", COURSE, "human")
    pos, _, quat, omega, _ = motion(np.arange(len(d)) / 100)
    np.testing.assert_allclose(d.pos, pos, atol=5e-4)
    np.testing.assert_allclose(d.omega, omega, atol=0.02)


def test_csv_errors(tmp_path):
    f = tmp_path / "f.csv"
    t = np.arange(0, 1, 0.02)
    write_csv(f, t, drop="qz")
    with pytest.raises(DemoError, match=r"missing columns \['qz'\]"):
        from_csv(f, COURSE, "human")
    write_csv(f, t, extra=True, drop="vy")
    with pytest.raises(DemoError, match="found only"):
        from_csv(f, COURSE, "human")
    write_csv(f, np.delete(t, range(10, 20)))
    with pytest.raises(DemoError, match="gap of 0.22 s after t = 0.180"):
        from_csv(f, COURSE, "human")
    write_csv(f, np.sort(np.append(t, 0.4)))
    with pytest.raises(DemoError, match="increase strictly, but does not at data row 22"):
        from_csv(f, COURSE, "human")
    write_csv(f, t)
    f.write_text(f.read_text().replace("\n0.020000000,", "\noops,"))
    with pytest.raises(DemoError, match="row 3 has a missing or non-numeric"):
        from_csv(f, COURSE, "human")
    write_csv(f, t)
    with pytest.raises(DemoError, match="course needs"):
        from_csv(f, dict(gate_pos=COURSE["gate_pos"]), "human")
