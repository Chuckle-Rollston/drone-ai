"""Live flying without a person: scripted stick input through the radio mapping, the flight rules, recording (format v2), replay and
the rebuilt observations. The reference for replays and observations is what happened during the recorded flight itself."""
import dataclasses
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from flying import fly, gap_course, random_course

from dronerl.demos import DemoError, load_demo
from dronerl.flights import load_flight, observations, replay, save_flight, validate
from dronerl.live import ARMED, ENDED, FLYING, READY, LiveFlight
from dronerl.physics import QuadParams, QuadSim
from dronerl.radio import Profile, ScriptedJoystick, raw_for


@pytest.fixture(scope="module")
def flown():
    return fly(random_course(6, seed=5))


def test_scripted_flight_end_to_end(flown, tmp_path):
    lv = flown
    assert lv.outcome == "success" and lv.gates == 6
    f = lv.flight()
    path = str(tmp_path / "f.npz")
    save_flight(path, f)
    g = load_flight(path)
    assert len(g) == len(f) and g.outcome == "success" and g.n_gates == 6 and g.source == "policy"
    np.testing.assert_array_equal(g.sim_state, f.sim_state)
    for k in ("gate_pos", "gate_yaw", "cylinders", "boxes", "start_pos"):
        np.testing.assert_array_equal(g.course[k], lv.course[k])       # the course is stored bit for bit
    # the radio's raw axes, mapped again, give the recorded commands
    np.testing.assert_array_equal(np.stack([lv.profile.action(r) for r in g.raw]), g.action)
    with pytest.raises(DemoError, match="version 2"):
        load_demo(path)


def test_replay_reproduces_the_trajectory(flown):
    f = flown.flight()
    pos, outcome, gates = replay(f)
    assert outcome == "success" and gates == 6
    np.testing.assert_array_equal(pos[:-1], f.pos)                       # nominal quad, no noise: bit for bit
    np.testing.assert_array_equal(pos[-1], f.final_state[:3])


def test_rebuilt_observations_are_the_live_ones(flown):
    f = flown.flight()
    (obs, priv), = observations([f])
    live = torch.stack(flown.log["obs"])
    assert torch.equal(obs, live)
    assert priv.shape[0] == len(f)


def test_randomised_flight_rebuilds_observations_exactly():
    lv = fly(random_course(4, seed=9), randomize=1.0, max_ticks=400)
    f = lv.flight()
    validate(f)
    (obs, _), = observations([f])
    assert torch.equal(obs, torch.stack(lv.log["obs"]))


def test_reversed_stick_is_caught(flown):
    f = flown.flight()
    bad = dataclasses.replace(f, action=f.action * np.array([1, -1, 1, 1], dtype=np.float32))
    with pytest.raises(DemoError, match="roll command and measured roll rate are anti-correlated"):
        validate(bad)


def test_arming_rules():
    prof = Profile()
    lv = LiveFlight(random_course(3, seed=2), prof)
    hover = lv.hover
    up = raw_for(prof, {"throttle": 0.5}, arm=True)
    down = raw_for(prof, {"throttle": -1.0}, arm=True)
    pos0 = lv.env.sim.pos.clone()
    assert lv.tick(up) == READY and "throttle down" in lv.message          # arming with throttle up is refused
    assert lv.tick(down) == ARMED
    assert lv.tick(down) == ARMED and torch.equal(lv.env.sim.pos, pos0)    # frozen until the throttle passes hover
    assert lv.tick(up) == FLYING and len(lv.log["action"]) == 1
    assert lv.tick(raw_for(prof, {"throttle": 0.5}, arm=False)) == ENDED and lv.outcome == "disarmed"
    assert lv.flight().outcome == "disarmed"
    assert lv.tick(raw_for(prof, {"throttle": -1.0}, arm=False)) == READY  # disarmed again: reset
    assert torch.equal(lv.env.sim.pos, pos0)
    assert hover == lv.hover


def test_reset_switch_restarts():
    prof = Profile(reset=Profile().arm.__class__(5))
    lv = LiveFlight(random_course(3, seed=2), prof)
    for r in [raw_for(prof, {"throttle": -1.0})] + [raw_for(prof, {"throttle": 0.6})] * 30:
        lv.tick(r)
    assert lv.phase == FLYING and len(lv.log["action"]) == 30
    lv.tick(raw_for(prof, {"throttle": 0.6}, reset=True))
    assert lv.phase == READY and not lv.log["action"]
    assert lv.tick(raw_for(prof, {"throttle": -1.0}, reset=True)) == ARMED     # holding the switch does not reset again


def test_scripted_joystick():
    j = ScriptedJoystick(np.arange(6, dtype=np.float32).reshape(3, 2), num_axes=2)
    assert [j.read()[0] for _ in range(4)] == [0, 2, 4, 4]


def test_simulator_state_round_trip():
    """A second simulator given the first's state and constants continues bit for bit; other envs are untouched."""
    g = torch.Generator().manual_seed(1)
    a, b = QuadSim(3, "cpu", QuadParams(), seed=4), QuadSim(3, "cpu", QuadParams(), seed=9)
    every = torch.ones(3, dtype=torch.bool)
    start = torch.tensor([[0.0, 0.0, 2.0]]).expand(3, 3)
    a.reset(every, start, torch.zeros(3, 3), torch.tensor([[1.0, 0, 0, 0]]).expand(3, 4), randomize=1.0)
    b.reset(every, start, torch.zeros(3, 3), torch.tensor([[1.0, 0, 0, 0]]).expand(3, 4), randomize=0.0)
    for _ in range(30):
        a.step(torch.rand(3, 4, generator=g) * 2 - 1)
    keep = b.get_state()[2].clone()
    mask = torch.tensor([True, True, False])
    b.set_state(mask, a.get_state(), a.get_params())
    assert torch.equal(b.get_state()[2], keep)
    assert torch.equal(b.get_state()[:2], a.get_state()[:2]) and torch.equal(b.get_params()[:2], a.get_params()[:2])
    a0, b0 = QuadSim(1, "cpu", seed=1), QuadSim(1, "cpu", seed=2)
    one = torch.ones(1, dtype=torch.bool)
    for _ in range(20):
        a0.step(torch.tensor([[0.3, 0.5, -0.2, 0.1]]))
    b0.set_state(one, a0.get_state(), a0.get_params())
    for _ in range(40):
        act = torch.rand(1, 4, generator=g) * 2 - 1
        a0.step(act)
        b0.step(act)
    assert torch.equal(a0.get_state(), b0.get_state())
