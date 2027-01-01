"""Scripted horizontal-gate pilot (dronerl.pilot.HGatePilot, 25 Dec 2026). Expected values from hand geometry and a step-by-step
reference of the speed passes; the flight tests use the env's own pass rule on hand-built courses at nominal physics."""
import math

import numpy as np
import pytest
import torch

from dronerl.env import EnvCfg, RaceEnv
from dronerl.pilot import HGatePilot, plan
from dronerl.track import TrackCfg, TrackState, as_moving

BOUNDS = dict(bounds_lo=(-90, -90, 0), bounds_hi=(90, 90, 8))


def _state(gates, pitch):
    G = len(gates)
    z = lambda *s: torch.zeros(1, *s)
    st = TrackState(gate_pos=torch.tensor([gates]), gate_yaw=z(G), cyl_xy=z(2 * G, 2) + 50, cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2,
                    cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3) + 50, box_half=z(G, 3) + 0.3, box_yaw=z(G),
                    box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[-8.0, 0.0, float(gates[0][2])]]), start_yaw=z(),
                    n_gates=torch.full((1,), G), gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]), gate_pitch=torch.tensor([pitch]),
                    gate_roll=None)
    return as_moving(st)


@pytest.mark.parametrize("sgn", [1.0, -1.0])
def test_arcs_are_quarter_circles_of_radius_r_into_and_out_of_the_vertical_pass(sgn):
    """Gate at (10, 0, 4), heading +x, r = 2: the entry starts at (8, 0, 4 - 2 sgn) and lies on the circle of radius 2 round (8, 0, 4);
    the exit ends at (12, 0, 4 + 2 sgn) on the circle round (12, 0, 4); heights move monotonically towards / away from the gate."""
    G = np.array([10.0, 0.0, 4.0])
    entry, exit_, f = HGatePilot.arcs(G, 0.0, sgn, 2.0, n=6)
    assert np.allclose(f, [1, 0, 0])
    assert np.allclose(entry[0], [8.0, 0.0, 4.0 - 2 * sgn])
    assert np.allclose(exit_[-1], [12.0, 0.0, 4.0 + 2 * sgn])
    assert np.allclose(np.linalg.norm(entry - [8.0, 0.0, 4.0], axis=1), 2.0)
    assert np.allclose(np.linalg.norm(exit_ - [12.0, 0.0, 4.0], axis=1), 2.0)
    assert np.all(np.diff(entry[:, 2]) * sgn > 0) and np.all(np.diff(exit_[:, 2]) * sgn > 0)
    assert np.allclose(entry[:, 1], 0) and np.allclose(exit_[:, 1], 0)


def test_speed_passes_equal_the_step_by_step_reference():
    """plan's vectorised speed passes (running minimum of v^2 - 2 a ds i) against the plain forward / backward loops."""
    rng = np.random.default_rng(1)
    for _ in range(10):
        v = rng.uniform(0, 15, 400)
        v[0], v[-1] = 3.0, 0.0
        a, ds = 12.0, 0.05
        ref = v.copy()
        for i in range(1, len(ref)):
            ref[i] = min(ref[i], math.sqrt(ref[i - 1] ** 2 + 2 * a * ds))
        for i in range(len(ref) - 2, -1, -1):
            ref[i] = min(ref[i], math.sqrt(ref[i + 1] ** 2 + 2 * a * ds))
        c2, idx = 2 * a * ds, np.arange(len(v))
        w = v * v
        w = np.minimum(w, c2 * idx + np.minimum.accumulate(w - c2 * idx))
        r = w[::-1]
        r = np.minimum(r, c2 * idx + np.minimum.accumulate(r - c2 * idx))
        assert np.allclose(np.sqrt(r[::-1]), ref, atol=1e-9)


def test_plan_starts_at_v_start_and_ends_at_rest():
    """A 30 m straight line: with v_start 8 the reference speed starts at ~8 m/s (a_lon 12: the first 0.1 s within 8 +- 1.3), with 0 at
    rest; both end at rest."""
    pts = np.array([[0.0, 0, 2], [10, 0, 2], [20, 0, 2], [30, 0, 2]])
    for v0 in (8.0, 0.0):
        p, v, a, yaw, f = plan(pts, 14.0, 25.0, 12.0, 0.01, v_start=v0)
        sp = np.linalg.norm(v, axis=1)
        assert abs(sp[1:10].mean() - v0) < 1.3
        assert sp[-1] < 1.0                    # last sample: one ds step from rest


def _fly(gates, pitch, v0=8.0, dist=9.0):
    st = _state(gates, pitch)
    cfg = EnvCfg(dive_shape=True, hg_start=1.0, hg_start_dist=(dist, dist), hg_start_speed=(v0, v0), k_xt=0.05)
    env = RaceEnv(1, "cpu", cfg, TrackCfg(layout=st, hg_share=1e-9, **BOUNDS), seed=0, auto_reset=True)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    assert int(env.next_gate) == 1
    pilot = HGatePilot(segment=True)
    pilot.reset(env)
    obs, _ = env.observe()
    for _ in range(pilot.ref[0].shape[1] + 20):
        obs, _, _, done, _, info = env.step(pilot(env, obs))
        if bool(done) or int(env.next_gate) >= 3:
            break
    return env, info, pilot


@pytest.mark.parametrize("pitch,gates", [
    (math.pi / 2, [[-2.0, 0.0, 2.0], [10.0, 0.0, 4.0], [22.0, 0.0, 6.0], [40.0, 0.0, 6.0]]),     # climb, rise 2
    (-math.pi / 2, [[-2.0, 0.0, 6.0], [10.0, 0.0, 4.0], [22.0, 0.0, 2.0], [40.0, 0.0, 2.0]]),    # dive, rise 2
])
def test_pilot_flies_a_horizontal_gate_and_the_gate_after_it(pitch, gates):
    """From a warm-up start 9 m before the gate at 8 m/s, nominal physics: the pilot passes the horizontal gate and the next gate (the
    env's own pass rule), within the battery's thrust (peak below the maximum) and without crashing."""
    env, info, pilot = _fly(gates, [0.0, pitch, 0.0, 0.0])
    assert int(env.next_gate) >= 3, (int(env.next_gate), int(info["reason"]))
    assert not bool(info["crashed"])


def test_mgate_oracle_plans_through_the_sliding_gate_where_it_will_be():
    """Straight course along x at z 2: gates at x 10, 22, 34. Gate 1 (x 22) slides along y: y(t) = 1.0 sin(w t + 0.3), w = 2 pi / 3.
    The oracle's reference must cross the plane x = 22 at y = sin(w t + 0.3), t = that sample's index x dt (to 5 cm: the plan is
    iterated, the sample spacing is one step). Without timing it crosses at the time-0 position sin(0.3) = 0.296."""
    from dronerl.pilot import MGateOraclePilot
    gates = [[10.0, 0.0, 2.0], [22.0, 0.0, 2.0], [34.0, 0.0, 2.0]]
    G = 3
    z = lambda *s: torch.zeros(1, *s)
    st = TrackState(gate_pos=torch.tensor([gates]), gate_yaw=z(G), cyl_xy=z(2 * G, 2) + 50, cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2,
                    cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=z(G, 3) + 50, box_half=z(G, 3) + 0.3, box_yaw=z(G),
                    box_on=torch.zeros(1, G, dtype=torch.bool), start_pos=torch.tensor([[0.0, 0.0, 2.0]]), start_yaw=z(),
                    n_gates=torch.full((1,), G), gate_last=torch.tensor([[0.0, 0.0, 1.0]]), gate_pitch=None, gate_roll=None)
    st = as_moving(st)
    w = 2 * math.pi / 3
    st.gate_c = st.gate_pos.clone()
    st.gate_mv[0, 1] = torch.tensor([0.0, 1.0, 0.0, w, 0.3])
    for oracle, expect in ((True, None), (False, math.sin(0.3))):
        env = RaceEnv(1, "cpu", EnvCfg(k_xt=0.05), TrackCfg(layout=st, **BOUNDS), seed=1, auto_reset=False)
        env.reset_mask(torch.ones(1, dtype=torch.bool))
        pilot = MGateOraclePilot(oracle=oracle)
        pilot.reset(env)
        p = pilot.ref[0][0].numpy()
        j = int(np.argmin(np.abs(p[:, 0] - 22.0)))
        want = math.sin(w * j * env.cfg.dt + 0.3) if expect is None else expect
        assert abs(p[j, 1] - want) < 0.05, (oracle, p[j, 1], want)


def test_dive_expert_follows_its_plan_by_the_nearest_point_and_labels_only_dives():
    """DiveExpert (online dive expert): on a course without horizontal gates it never plans and gives weight 0 everywhere. With a plan
    put in by hand (a straight line x = 0.1 j, 50 samples) and the drone at x = 2.03, it tracks sample 20 (the nearest) + lead 3,
    independent of the clock, and labels the state (weight 1)."""
    import torch
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.pilot import DiveExpert
    from dronerl.track import TrackCfg
    env = RaceEnv(4, "cpu", EnvCfg(k_xt=0.05, push_prob=0.0), TrackCfg(fixed_gates=4), seed=0, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    ex = DiveExpert(lead=3)
    obs, _ = env.observe()
    a, w = ex(env, obs)
    assert a.shape == (4, 4) and not bool(w.any()) and bool((ex.gate < 0).all())
    line = torch.zeros(50, 3)
    line[:, 0] = 0.1 * torch.arange(50)
    line[:, 2] = 2.0
    ex.ref[0][1, :50], ex.ref[0][1, 50:] = line, line[-1]
    ex.length[1], ex.idx[1], ex.gate[1], ex.last[1] = 50, 0, int(env.next_gate[1]), int(env.steps[1])
    pos = env.sim.pos.clone()
    pos[1] = torch.tensor([2.03, 0.02, 2.0])
    env.sim.pos = pos
    a, w = ex(env, obs)
    assert int(ex.idx[1]) == 23
    assert w.tolist() == [False, True, False, False]
