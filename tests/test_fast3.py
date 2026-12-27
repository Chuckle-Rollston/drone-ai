"""fs3 reward terms: lap-speed success bonus (EnvCfg.r_lap_fast / lap_ref) and near-miss cost (k_near / near_clear).
Expected values by hand (numpy box / cylinder distances, the success formula), never from env.py."""
import numpy as np
import torch

from dronerl import divecourses as dc
from dronerl.courses import from_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import TrackCfg

C = dict(dc.practice(2.0))
C.pop("gate_pitch"), C.pop("gate_roll")          # every gate upright, heading +x
C["cylinders"] = np.full_like(C["cylinders"], np.nan)          # no obstacles ...
C["boxes"] = np.full_like(C["boxes"], np.nan)
GA = C["gate_pos"][0].astype(float)
CYL = np.array([GA[0] - 6.0, 0.8, 0.3, 12.0])                     # ... except one tall pole on leg 0 (x, y, r, h)
C1 = dict(C)
C1["cylinders"] = C["cylinders"].copy()
C1["cylinders"][0] = CYL
HALF, BORDER, DEPTH, RAD = 0.76, 0.20, 0.10, 0.17


def step(cfg, pos, vel, course=C, **state):
    env = RaceEnv(1, "cpu", cfg, TrackCfg(layout=from_arrays([course])), seed=0, auto_reset=False)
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
    for k, v in state.items():
        setattr(env, k, torch.tensor([v], dtype=getattr(env, k).dtype))
    _, _, rew, done, _, info = env.step(torch.tensor([[float(env.sim.hover_action()[0]), 0.0, 0.0, 0.0]]))
    return float(rew[0]), env.sim.pos[0].double().numpy(), info, env


def box_dist(p, lo, hi):
    q = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return float(np.linalg.norm(q))


def frame_clear(p, g):
    """Surface distance from the drone sphere at p to gate g's square frame (four bars), gate heading +x."""
    d = p - g
    a, b = HALF + BORDER, DEPTH / 2
    bars = [((-b, -a, HALF), (b, a, a)), ((-b, -a, -a), (b, a, -HALF)), ((-b, HALF, -a), (b, a, a)), ((-b, -a, -a), (b, -HALF, a))]
    return min(box_dist(d, np.array(lo), np.array(hi)) for lo, hi in bars) - RAD


def near_cost(c, k=1.0, clear=0.3):
    return k * max(0.0, clear - c) / clear


def test_near_frame_inside_outside_and_behind():
    for off in ([0.0, HALF - RAD - 0.1, 0.0], [0.0, 0.0, -(HALF - RAD - 0.05)], [0.0, HALF + BORDER + RAD + 0.05, 0.0],
                [-0.3, HALF + 0.1, 0.0], [0.0, 0.2, 0.1]):
        pos = (GA + np.array(off)).tolist()
        r1, p1, info, _ = step(EnvCfg(k_near=1.0, push_prob=0.0), pos, [0.0, 0.0, 0.0])
        r0, *_ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0])
        assert not bool(info["crashed"][0])
        want = near_cost(frame_clear(p1, GA))
        assert abs((r1 - r0) + want) < 1e-4, (off, r1 - r0, want)
    assert want == 0.0                                               # the centre of the opening costs nothing


def test_near_pole_and_scaling():
    for gap, k, clear in ((0.1, 1.0, 0.3), (0.05, 0.4, 0.5), (0.4, 1.0, 0.3)):
        pos = [CYL[0], CYL[1] - CYL[2] - RAD - gap, 3.0]
        r1, p1, info, env = step(EnvCfg(k_near=k, near_clear=clear, push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
        r0, *_ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
        assert np.allclose(env.course.state.cyl_xy[0, 0].numpy(), CYL[:2]) and abs(float(env.course.state.cyl_r[0, 0]) - CYL[2]) < 1e-6
        c = np.hypot(p1[0] - CYL[0], p1[1] - CYL[1]) - CYL[2] - RAD
        c = min(c, frame_clear(p1, GA))
        assert abs((r1 - r0) + near_cost(c, k, clear)) < 1e-4, (gap, r1 - r0, c)


def test_near_off_is_identical_and_no_cost_on_a_crash():
    pos = [CYL[0], CYL[1] - CYL[2] - RAD - 0.1, 3.0]
    r1, *_ = step(EnvCfg(k_near=0.0, push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
    assert r1 == r0
    pos = [CYL[0], CYL[1] - CYL[2] - RAD + 0.05, 3.0]                # touching the pole: a crash, not a near miss
    r1, _, info, _ = step(EnvCfg(k_near=1.0, push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0], course=C1)
    assert bool(info["crashed"][0]) and abs(r1 - r0) < 1e-6


def test_lap_bonus_on_success():
    G = len(C["gate_yaw"])
    pos = [C["gate_pos"][-1][0] + 5.0, 0.0, 2.0]
    for lap, R, ref, g0 in ((0.8 * G, 10.0, 0.9, 0), (0.6 * G, 4.0, 1.0, 0), (1.0 * G, 10.0, 0.9, 0), (0.6 * G, 10.0, 0.9, 2)):
        kw = dict(next_gate=G, since_g2=60, lap=lap, gate0=g0)
        r1, _, info, env = step(EnvCfg(r_lap_fast=R, lap_ref=ref, push_prob=0.0), pos, [0.0, 0.0, 0.0], **kw)
        r0, _, info0, _ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0], **kw)
        assert bool(info["success"][0]) and bool(info0["success"][0])
        want = R * G * max(0.0, 1 - (lap / G) / ref) if g0 == 0 else 0.0
        assert abs((r1 - r0) - want) < 1e-4 * max(1.0, want), (lap, r1 - r0, want)


def test_lap_bonus_only_on_success():
    G = len(C["gate_yaw"])
    pos = [C["gate_pos"][-1][0] + 5.0, 0.0, 2.0]
    kw = dict(next_gate=G, since_g2=10, lap=0.5 * G, gate0=0)          # too early after the last gate
    r1, _, info, _ = step(EnvCfg(r_lap_fast=10.0, push_prob=0.0), pos, [0.0, 0.0, 0.0], **kw)
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, [0.0, 0.0, 0.0], **kw)
    assert not bool(info["success"][0]) and abs(r1 - r0) < 1e-6
