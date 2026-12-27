"""EnvCfg.k_invert_dive / k_spin_dive: the dive attitude terms. Expected values by hand (numpy) from the state after the step:
reward difference k * clamp(-(R e_z) . e_z, 0, 1) inside the window and exactly 0 outside it, on upright courses, or when off."""
import math

import numpy as np
import torch

from dronerl import divecourses as dc
from dronerl.courses import from_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import TrackCfg

C = dc.practice(2.0)                     # gate A (0), dive gate 1 (1), flat gates 2-4, gate 5 (5), exit gate (6)


def upright(c):
    c = dict(c)
    c.pop("gate_pitch"), c.pop("gate_roll")
    return c


def step(cfg, pos, roll_deg, next_gate, course=C, omega=(0.0, 0.0, 0.0), dive_roll=None):
    env = RaceEnv(1, "cpu", cfg, TrackCfg(layout=from_arrays([course])), seed=0, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    st = env.sim.get_state().clone()
    off = 0
    for name, w in env.sim.state_layout():
        if name == "pos":
            st[0, off:off + 3] = torch.tensor(pos)
        if name == "quat":
            h = math.radians(roll_deg) / 2
            st[0, off:off + 4] = torch.tensor([math.cos(h), math.sin(h), 0.0, 0.0])
        if name == "vel":
            st[0, off:off + 3] = 0.0
        if name == "omega":
            st[0, off:off + 3] = torch.tensor(omega)
        off += w
    env.sim.set_state(torch.ones(1, dtype=torch.bool), st)
    env.next_gate = torch.tensor([next_gate])
    if dive_roll is not None:
        env.dive_roll = torch.tensor([dive_roll])
    _, _, rew, done, _, _ = env.step(torch.tensor([[float(env.sim.hover_action()[0]), 0.0, 0.0, 0.0]]))
    assert not bool(done[0])
    w, x, y, z = env.sim.quat[0].double().numpy()
    return float(rew[0]), 1 - 2 * (x * x + y * y), float(env.sim.omega[0, 0]) * cfg.dt, env


def diff(pos, roll, ng, course=C, k=1.0):
    r1, up, _, _ = step(EnvCfg(k_invert_dive=k, push_prob=0.0), pos, roll, ng, course)
    r0, _, _, _ = step(EnvCfg(push_prob=0.0), pos, roll, ng, course)
    return r1 - r0, k * min(max(-up, 0.0), 1.0)


G1 = C["gate_pos"][1].astype(float)
G2 = C["gate_pos"][2].astype(float)
NEAR = [G1[0] - 1.0, 0.0, G1[2]]          # 1 m before dive gate 1 (inside invert_from = 2 m)
FAR = [G1[0] - 5.0, 0.0, G1[2]]
ABOVE2 = [G2[0] - 0.3, 0.0, G2[2] + 0.8]   # over the first flat gate


def test_inverted_before_gate1_gets_full_reward():
    got, expect = diff(NEAR, 180.0, 1)
    assert abs(got - expect) < 1e-4 and expect > 0.99


def test_upright_and_knife_edge_get_nothing():
    for roll in (0.0, 90.0):
        got, expect = diff(NEAR, roll, 1)
        assert abs(got - expect) < 1e-4 and expect < 1e-3


def test_part_inverted_scales():
    got, expect = diff(NEAR, 135.0, 1, k=0.5)
    assert abs(got - expect) < 1e-4 and abs(expect - 0.5 * math.cos(math.radians(45))) < 0.01


def test_on_flat_gate_legs_rewarded():
    got, expect = diff(ABOVE2, 180.0, 2)
    assert abs(got - expect) < 1e-4 and expect > 0.99


def test_outside_window_nothing():
    assert diff(FAR, 180.0, 1)[0] == 0.0                     # gate 1 too far away
    assert diff(ABOVE2, 180.0, 5)[0] == 0.0                  # leg to gate 5: room to roll upright
    A = C["gate_pos"][0].astype(float)
    assert diff([A[0] - 1.0, 0.0, A[2]], 180.0, 0)[0] == 0.0  # 1 m before gate A (an upright gate, not a dive's gate 1)


def test_upright_course_unchanged():
    u = upright(C)
    for pos, ng in ((NEAR, 1), (ABOVE2, 2)):
        r1 = step(EnvCfg(k_invert_dive=1.0, k_spin_dive=1.0, push_prob=0.0), pos, 180.0, ng, u, omega=(20.0, 0, 0))[0]
        r0 = step(EnvCfg(push_prob=0.0), pos, 180.0, ng, u, omega=(20.0, 0, 0))[0]
        assert r1 == r0


def spin(pos, ng, dive_roll, omega=20.0):
    r1, _, dr, env = step(EnvCfg(k_spin_dive=1.0, push_prob=0.0), pos, 0.0, ng, omega=(omega, 0, 0), dive_roll=dive_roll)
    r0 = step(EnvCfg(push_prob=0.0), pos, 0.0, ng, omega=(omega, 0, 0))[0]
    return r0 - r1, dr, float(env.dive_roll[0])


def test_spin_cost_beyond_half_turn_before_gate1():
    cost, dr, acc = spin(NEAR, 1, 3.0)                       # 3.0 rad + ~0.2 this step > pi
    assert dr > 0.1 and abs(acc - (3.0 + dr)) < 1e-5 and abs(cost - dr) < 1e-5
    cost, dr, acc = spin(NEAR, 1, 2.0)                       # still under pi
    assert cost == 0.0 and abs(acc - (2.0 + dr)) < 1e-5


def test_spin_after_gate1_allows_a_full_turn():
    assert spin(ABOVE2, 2, 3.2)[0] == 0.0                    # past gate 1 the limit is 2 pi
    cost, dr, _ = spin(ABOVE2, 2, 6.2)
    assert abs(cost - dr) < 1e-5 and dr > 0.1
    cost, dr, _ = spin(ABOVE2, 2, -6.2, omega=-20.0)         # either direction
    assert abs(cost - abs(dr)) < 1e-5


def test_spin_resets_outside_window():
    cost, _, acc = spin(FAR, 1, 6.2)
    assert cost == 0.0 and acc == 0.0


def test_oscillation_cost_counts_back_and_forth():
    """k_osc_dive: total |roll| before gate 1; rolling back (negative rate) after +3.0 rad of roll still counts."""
    def osc(pos, ng, acc, omega):
        cfg = EnvCfg(k_osc_dive=1.0, push_prob=0.0)
        r0 = step(EnvCfg(push_prob=0.0), pos, 0.0, ng, omega=(omega, 0, 0))[0]
        e = RaceEnv(1, "cpu", cfg, TrackCfg(layout=from_arrays([C])), seed=0, auto_reset=False)
        e.fixed_difficulty = 0.0
        e.reset_mask(torch.ones(1, dtype=torch.bool))
        e.sim.set_state(torch.ones(1, dtype=torch.bool), env_state(pos, omega, e))
        e.next_gate = torch.tensor([ng])
        e.dive_osc = torch.tensor([acc])
        _, _, r1, _, _, _ = e.step(torch.tensor([[float(e.sim.hover_action()[0]), 0.0, 0.0, 0.0]]))
        return r0 - float(r1[0]), abs(float(e.sim.omega[0, 0])) * cfg.dt, float(e.dive_osc[0])
    cost, da, acc = osc(NEAR, 1, 3.0, -20.0)
    assert da > 0.1 and abs(acc - (3.0 + da)) < 1e-5 and abs(cost - da) < 1e-5
    cost, da, acc = osc(NEAR, 1, 2.0, -20.0)
    assert cost == 0.0 and abs(acc - (2.0 + da)) < 1e-5
    cost, _, acc = osc(ABOVE2, 2, 6.0, -20.0)                # past gate 1: no oscillation cost, reset
    assert cost == 0.0 and acc == 0.0


def env_state(pos, omega, env):
    st = env.sim.get_state().clone()
    off = 0
    for name, w in env.sim.state_layout():
        if name == "pos":
            st[0, off:off + 3] = torch.tensor(pos)
        if name == "quat":
            st[0, off:off + 4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        if name == "vel":
            st[0, off:off + 3] = 0.0
        if name == "omega":
            st[0, off:off + 3] = torch.tensor([omega, 0.0, 0.0])
        off += w
    return st


def test_dive_start_state():
    """dive_start=1: every reset starts 1-1.5 m before gate 1 (column 1), 0-0.4 m above its centre, |lateral| <= 0.3, bank 120-180 deg
    (from the rotation matrix: atan2(R21, R22)), nose 15-35 deg down (world z of body x = R20 = -sin(nose)), 6-10 m/s."""
    n = 256
    env = RaceEnv(n, "cpu", EnvCfg(dive_start=1.0, push_prob=0.0), TrackCfg(layout=from_arrays([C] * n)), seed=3, auto_reset=True)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    p = env.sim.pos.double().numpy()
    v = env.sim.vel.double().numpy()
    w, x, y, z = env.sim.quat.double().numpy().T
    R20, R21, R22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    bank = np.degrees(np.abs(np.arctan2(R21, R22)))
    nose = np.degrees(-np.arcsin(R20))
    assert (env.next_gate == 1).all()
    before = G1[0] - p[:, 0]                                 # gate 1 faces +x (yaw 0) on the practice course
    assert before.min() > 0.99 and before.max() < 1.51
    assert np.abs(p[:, 1] - G1[1]).max() <= 0.3 + 1e-5 and (p[:, 2] - G1[2]).min() > -1e-5 and (p[:, 2] - G1[2]).max() < 0.4 + 1e-5
    assert bank.min() > 110 and nose.min() > 10 and nose.max() < 40     # quat noise at level 0 is +-0.06 rad
    sp = np.linalg.norm(v, axis=1)
    assert sp.min() > 5.9 and sp.max() < 10.1 and (v[:, 2] < 0).all() and (v[:, 0] > 5).all()


def test_dive_start_off_and_upright_courses_unchanged():
    n = 16
    a = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0), TrackCfg(layout=from_arrays([C] * n)), seed=3, auto_reset=True)
    b = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0, dive_start=1.0), TrackCfg(layout=from_arrays([upright(C)] * n)), seed=3, auto_reset=True)
    c = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0), TrackCfg(layout=from_arrays([upright(C)] * n)), seed=3, auto_reset=True)
    assert (a.next_gate == 0).all()
    assert torch.equal(b.sim.pos, c.sim.pos) and torch.equal(b.sim.quat, c.sim.quat) and torch.equal(b.sim.vel, c.sim.vel)
