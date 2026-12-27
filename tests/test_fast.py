"""Speed shaping (EnvCfg.r_gate_fast / gate_tau, k_fast / fast_vref / fast_vcap, priv_leg_time) and both elements on one course
(TrackCfg.split_pl3 / split_room). Expected values by hand (numpy) from the states before and after the step, never from env.py."""
import math

import numpy as np
import torch

from dronerl import divecourses as dc
from dronerl.courses import from_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import Track, TrackCfg, pl3_legs, split_legs

C = dict(dc.practice(2.0))
C.pop("gate_pitch"), C.pop("gate_roll")          # every gate upright: gate A at (12, 0, z1), heading +x
GA = C["gate_pos"][0].astype(float)


def step(cfg, pos, vel, leg_steps=None):
    env = RaceEnv(1, "cpu", cfg, TrackCfg(layout=from_arrays([C])), seed=0, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    st = env.sim.get_state().clone()
    off = 0
    for name, w in env.sim.state_layout():
        if name == "pos":
            st[0, off:off + 3] = torch.tensor(pos)
        if name == "quat":
            st[0, off:off + 4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        if name == "vel":
            st[0, off:off + 3] = torch.tensor(vel)
        if name == "omega":
            st[0, off:off + 3] = 0.0
        off += w
    env.sim.set_state(torch.ones(1, dtype=torch.bool), st)
    if leg_steps is not None:
        env.leg_steps = torch.tensor([leg_steps])
    p0 = env.sim.pos[0].double().numpy().copy()
    _, priv, rew, done, _, info = env.step(torch.tensor([[float(env.sim.hover_action()[0]), 0.0, 0.0, 0.0]]))
    return float(rew[0]), p0, env.sim.pos[0].double().numpy(), env.sim.vel[0].double().numpy(), info, priv, env


def test_k_fast_scales_progress_by_speed():
    for v, k, vref, cap in ((12.0, 1.0, 20.0, 30.0), (6.0, 0.5, 10.0, 30.0), (35.0, 1.0, 20.0, 30.0)):
        pos, vel = [GA[0] - 6.0, 0.3, GA[2]], [v, 0.0, 0.0]
        r1, p0, p1, v1, _, _, _ = step(EnvCfg(k_fast=k, fast_vref=vref, fast_vcap=cap, push_prob=0.0), pos, vel)
        r0, *_ = step(EnvCfg(push_prob=0.0), pos, vel)
        closed = np.linalg.norm(GA - p0) - np.linalg.norm(GA - p1)
        want = k * closed * min(np.linalg.norm(v1), cap) / vref
        assert closed > 0.05
        assert abs((r1 - r0) - want) < 1e-4 * max(1.0, abs(want)), (v, r1 - r0, want)


def test_k_fast_moving_away_costs():
    pos, vel = [GA[0] - 6.0, 0.0, GA[2]], [-10.0, 0.0, 0.0]
    r1, p0, p1, v1, _, _, _ = step(EnvCfg(k_fast=1.0, push_prob=0.0), pos, vel)
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, vel)
    closed = np.linalg.norm(GA - p0) - np.linalg.norm(GA - p1)
    assert closed < -0.05
    assert abs((r1 - r0) - closed * np.linalg.norm(v1) / 20.0) < 1e-4


def test_gate_bonus_decays_with_leg_time():
    pos, vel = [GA[0] - 0.03, 0.0, GA[2]], [6.0, 0.0, 0.0]        # crosses gate A's plane this step
    for tau, steps in ((1.0, 49), (0.5, 120), (2.0, 0)):
        r1, _, _, _, info, _, _ = step(EnvCfg(r_gate_fast=20.0, gate_tau=tau, push_prob=0.0), pos, vel, leg_steps=steps)
        r0, _, _, _, info0, _, _ = step(EnvCfg(push_prob=0.0), pos, vel, leg_steps=steps)
        assert bool(info["passed"][0]) and bool(info0["passed"][0])
        want = 20.0 * math.exp(-(steps + 1) * 0.01 / tau)          # the counter includes this step
        assert abs((r1 - r0) - want) < 1e-4, (tau, r1 - r0, want)


def test_gate_bonus_only_on_a_pass_and_counter_resets():
    pos, vel = [GA[0] - 4.0, 0.0, GA[2]], [6.0, 0.0, 0.0]
    r1, _, _, _, info, _, env = step(EnvCfg(r_gate_fast=20.0, push_prob=0.0), pos, vel, leg_steps=30)
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, vel, leg_steps=30)
    assert not bool(info["passed"][0]) and abs(r1 - r0) < 1e-6
    assert int(env.leg_steps[0]) == 31
    _, _, _, _, info, _, env = step(EnvCfg(r_gate_fast=20.0, push_prob=0.0), [GA[0] - 0.03, 0.0, GA[2]], vel, leg_steps=30)
    assert bool(info["passed"][0]) and int(env.leg_steps[0]) == 0


def test_priv_leg_time_column():
    pos, vel = [GA[0] - 4.0, 0.0, GA[2]], [6.0, 0.0, 0.0]
    *_, priv1, _ = step(EnvCfg(priv_leg_time=True, push_prob=0.0), pos, vel, leg_steps=40)
    *_, priv0, _ = step(EnvCfg(push_prob=0.0), pos, vel, leg_steps=40)
    assert priv1.shape[1] == priv0.shape[1] + 1
    assert torch.equal(priv1[:, :-1], priv0)
    assert abs(float(priv1[0, -1]) - 0.41) < 1e-6


KW = dict(gen=1, leg_cyl=5, leg_box=2, pl3_share=1.0, split_share=1.0, split_tries=8, max_gates=15, pl3_room=True)


def courses(**kw):
    t = Track(256, "cpu", TrackCfg(**{**KW, **kw}), seed=3)
    t.reset(torch.ones(256, dtype=torch.bool), torch.ones(256))
    return t.state


def tri(st, i, x):
    """Pairwise centre distances and yaw differences of the loop's three gates x, x+1, x+2 of course i."""
    p, y = st.gate_pos[i, x:x + 3].double().numpy(), st.gate_yaw[i, x:x + 3].double().numpy()
    d = [np.linalg.norm(p[a] - p[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    w = [f(y[a] - y[b]) for a, b in ((0, 1), (0, 2)) for f in (math.cos, math.sin)]
    return np.array(d + w + [p[1, 2] - p[0, 2]])


def test_split_pl3_both_on_one_course_away_from_the_loop_and_rigid():
    both, alone = courses(split_pl3=True, split_room=True), courses(split_room=True)
    sp = split_legs(both)
    el = pl3_legs(both) & ~sp
    has = el.any(1) & sp.any(1)
    assert int(has.sum()) > 64
    assert not bool((pl3_legs(alone) & ~split_legs(alone)).any(1).logical_and(split_legs(alone).any(1)).any())   # off: never both
    el0 = pl3_legs(alone)
    for i in torch.nonzero(has)[:, 0].tolist():
        x = int(el[i].float().argmax()) - 1            # loop gate x (final columns)
        L = int(sp[i].float().argmax())
        U = L - 1
        assert L <= x - 2 or U >= x + 3, (i, x, U, L)  # U is not a loop gate nor the gate before x
        x0 = int(el0[i].float().argmax()) - 1          # the same course without the split-S (same random numbers before it)
        assert np.allclose(tri(both, i, x), tri(alone, i, x0), atol=1e-4)


def test_split_room_draws_three_gates_fewer():
    st = courses(pl3_share=0.0, split_share=0.0, split_room=True)
    assert int(st.n_gates.max()) <= 15 - 3
