"""Radio mapping and rates. Expected values are worked out by hand from Betaflight's formulas (rc.c) and the channel layouts."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.radio import Axis, Profile, Rates, Switch, actual_rate, betaflight_rate, calibrate, raw_for, thrust_to_stick


@pytest.mark.parametrize("x, rates, want", [
    (1.0, (1.0, 0.70, 0.0), 200 / 0.3),                  # Betaflight defaults: 666.7 deg/s at full stick
    (0.5, (1.0, 0.70, 0.0), 100 / 0.65),                 # 200 * 0.5 / (1 - 0.35)
    (-0.5, (1.0, 0.70, 0.0), -100 / 0.65),
    (0.5, (1.0, 0.70, 0.5), 200 * 0.28125 / 0.65),       # expo: 0.5 * 0.125 * 0.5 + 0.5 * 0.5 = 0.28125
    (0.2, (2.5, 0.0, 0.0), 200 * (2.5 + 14.54 * 0.5) * 0.2),   # rc rate above 2: 2.5 + 14.54 * 0.5 = 9.77
    (0.0, (1.0, 0.70, 0.3), 0.0),
    (1.0, (2.55, 1.0, 0.0), 1998.0),                     # Betaflight's cap
])
def test_betaflight_rates(x, rates, want):
    assert float(betaflight_rate(x, *rates)) == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("x, rates, want", [
    (1.0, (70, 670, 0.0), 670.0),
    (0.5, (70, 670, 0.0), 35 + 600 * 0.25),              # e = |x| * x = 0.25
    (0.5, (70, 670, 0.5), 35 + 600 * 0.5 * (0.5 ** 5 * 0.5 + 0.5 * 0.5)),
    (-1.0, (100, 50, 0.0), -100.0),                      # max below centre: no stick movement term
])
def test_actual_rates(x, rates, want):
    assert float(actual_rate(x, *rates)) == pytest.approx(want, rel=1e-9)


def test_rate_inverse_and_warning():
    r = Rates()
    for deg in (-600.0, -20.0, 0.0, 153.84615, 343.77):
        assert float(r.deg_s("roll", r.stick_for("roll", deg))) == pytest.approx(deg, abs=1e-6)
    w = r.warnings()
    assert len(w) == 1 and w[0].startswith("yaw")          # 667 > 344 deg/s; roll and pitch (688 deg/s) fit
    # 200 x / (1 - 0.7 x) = 343.77 deg/s (6 rad/s)  ->  x = 343.77 / (200 + 0.7 * 343.77) = 0.780
    assert "78 % stick" in w[0]


def test_action_from_sticks_hand_values():
    prof = Profile()                                       # AETR, yaw reported right-positive
    raw = np.zeros(8)
    raw[2] = 0.0                                           # throttle at mid travel
    raw[0] = 0.5                                           # roll half right
    raw[3] = -1.0                                          # rudder full left (raw negative)
    a = prof.action(raw)
    # speed curve: w = 340 + 0.5 (2703 - 340) = 1521.5 rad/s; (w^2 - 340^2) / (2703^2 - 340^2) = 0.305866 -> 2 * 0.305866 - 1
    assert a[0] == pytest.approx(-0.388268, abs=1e-5)
    assert a[1] == pytest.approx(math.radians(100 / 0.65) / 12, abs=1e-6)     # 153.8 deg/s of 12 rad/s
    assert a[2] == 0.0
    assert a[3] == 1.0                                     # 667 deg/s left, clipped at the sim's 6 rad/s
    lin = Profile(throttle_curve="linear")
    assert lin.action(raw)[0] == pytest.approx(0.0)
    raw[2] = -1.0
    assert prof.action(raw)[0] == pytest.approx(-1.0)
    raw[2] = 1.0
    assert prof.action(raw)[0] == pytest.approx(1.0)
    for t in (-1.0, -0.6, 0.0, 0.7, 1.0):                  # thrust_to_stick inverts the curve
        r = np.zeros(8)
        r[2] = float(thrust_to_stick(t))
        assert prof.action(r)[0] == pytest.approx(t, abs=1e-5)


def test_channel_orders_and_reversals():
    """The same physical stick positions on an AETR radio and on a TAER radio with reversed elevator give the same command."""
    aetr = Profile()
    taer = Profile(throttle=Axis(0), roll=Axis(1), pitch=Axis(2, invert=True), yaw=Axis(3, invert=True), arm=Switch(4))
    # throttle 75 % up, roll 20 % left, pitch 40 % forward, yaw 10 % right, armed
    a_raw = np.array([-0.2, 0.4, 0.5, 0.1, 1.0, 0, 0, 0])
    t_raw = np.array([0.5, -0.2, -0.4, 0.1, 1.0, 0, 0, 0])
    for prof, raw in ((aetr, a_raw), (taer, t_raw)):
        s = prof.sticks(raw)
        assert s["throttle"] == pytest.approx(0.5) and s["roll"] == pytest.approx(-0.2)
        assert s["pitch"] == pytest.approx(0.4) and s["yaw"] == pytest.approx(-0.1)   # right = negative yaw (turn right)
        assert prof.armed(raw)
    np.testing.assert_allclose(aetr.action(a_raw), taer.action(t_raw), atol=1e-7)
    assert not aetr.armed(np.zeros(8) - 1)


def test_calibrated_ends_and_centre():
    ax = Axis(1, lo=-0.8, mid=0.1, hi=0.9)
    assert ax(np.array([0, 0.9]))[()] == pytest.approx(1.0)
    assert ax(np.array([0, 0.5]))[()] == pytest.approx(0.5)      # (0.5 - 0.1) / 0.8
    assert ax(np.array([0, -0.35]))[()] == pytest.approx(-0.5)   # (-0.35 - 0.1) / 0.9
    assert ax(np.array([0, 0.1]))[()] == 0.0
    assert ax(np.array([0, 1.0]))[()] == 1.0                     # clipped


def test_calibrate_detects_taer_with_reversals():
    """Synthetic radio: TAER, pitch reversed, throttle reversed, centre offsets, arm on channel 6 (low = armed), reset on channel 8."""
    rest = np.array([1.0, 0.02, -0.01, 0.0, -1.0, 1.0, 0.0, -1.0])     # throttle down reads +1 (reversed)
    def at(**ch):
        x = rest.copy()
        for k, v in ch.items():
            x[int(k[1:])] = v
        return np.tile(x, (5, 1)) + np.random.default_rng(0).normal(0, 0.002, (5, 8))
    moves = dict(throttle_up=at(c0=-0.98), roll_right=at(c1=0.97), roll_left=at(c1=-0.95), pitch_up=at(c2=-0.99), pitch_down=at(c2=0.96),
                 yaw_left=at(c3=-1.0), yaw_right=at(c3=1.0))
    prof = calibrate(rest, moves, dict(arm=at(c5=-1.0), reset=at(c7=1.0)))
    assert (prof.throttle.index, prof.throttle.invert) == (0, True)
    assert (prof.roll.index, prof.roll.invert) == (1, False)
    assert (prof.pitch.index, prof.pitch.invert) == (2, True)
    assert (prof.yaw.index, prof.yaw.invert) == (3, True)
    assert prof.arm.index == 5 and prof.arm.invert and prof.reset.index == 7 and not prof.reset.invert
    assert prof.sticks(rest)["throttle"] == pytest.approx(-1.0, abs=0.01)
    assert prof.sticks(moves["pitch_up"][0])["pitch"] == pytest.approx(1.0, abs=0.01)
    assert not prof.armed(rest) and prof.armed(moves["yaw_left"][0] * 0 + at(c5=-1.0)[0])
    # raw_for inverts the profile
    s = dict(throttle=0.3, roll=-0.4, pitch=0.25, yaw=0.9)
    got = prof.sticks(raw_for(prof, s, arm=True))
    for k, v in s.items():
        assert got[k] == pytest.approx(v, abs=1e-5)
    with pytest.raises(ValueError, match="uses already"):
        calibrate(rest, dict(moves, yaw_left=at(c1=-1.0), yaw_right=at(c1=1.0)))


def test_profile_file_round_trip(tmp_path):
    prof = Profile(roll=Axis(1, True, -0.9, 0.05, 0.95), reset=Switch(6, 0.3, True), rates=Rates("actual", (70, 800, 0.2), (70, 800, 0.2), (60, 400, 0)))
    path = str(tmp_path / "r.json")
    prof.save(path)
    back = Profile.load(path)
    assert back == prof


def test_calibrate_keep_discard_on_one_three_position_switch():
    rest = np.array([0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0])        # AETR, ch6 = 3-position switch in the middle
    def at(i, v):
        x = rest.copy()
        x[i] = v
        return np.tile(x, (3, 1))
    moves = dict(throttle_up=at(2, 1.0), roll_right=at(0, 1.0), roll_left=at(0, -1.0), pitch_up=at(1, 1.0), pitch_down=at(1, -1.0),
                 yaw_left=at(3, -1.0), yaw_right=at(3, 1.0))
    prof = calibrate(rest, moves, dict(arm=at(4, 1.0), reset=None, rewind=at(6, 1.0), keep=at(5, -1.0), discard=at(5, 1.0)))
    assert prof.keep.index == prof.discard.index == 5 and prof.rewind.index == 6 and prof.reset is None
    up, mid, down = at(5, -1.0)[0], rest, at(5, 1.0)[0]
    assert (bool(prof.keep(up)), bool(prof.discard(up))) == (True, False)
    assert (bool(prof.keep(mid)), bool(prof.discard(mid))) == (False, False)
    assert (bool(prof.keep(down)), bool(prof.discard(down))) == (False, True)
    assert Profile.from_dict(prof.to_dict()) == prof
    r = raw_for(prof, {"throttle": -1.0}, discard=True)
    assert bool(prof.discard(r)) and not prof.keep(r) and not prof.rewind(r)
