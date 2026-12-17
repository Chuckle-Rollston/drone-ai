"""Shortest path through the gates, flown path length and the path-length reward (CPU)."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl import path
from dronerl.env import EnvCfg, RaceEnv
from dronerl.mathutils import quat_from_euler
from dronerl.track import TrackCfg

H = 0.59


def solve(start, gates, yaws, n=None):
    g, y = torch.tensor([gates], dtype=torch.float32), torch.tensor([yaws], dtype=torch.float32)
    line, L = path.solve(torch.tensor([start], dtype=torch.float32), g, y, torch.tensor([n or len(gates)]), H)
    return path.corners(line, g, y)[0], L.item()


def test_known_layouts():
    assert solve([0, 0, 2], [[10, 0, 2], [20, 0, 2], [30, 0, 2]], [0, 0, 0])[1] == pytest.approx(30, abs=1e-4)          # straight
    q, L = solve([0, 0, 2], [[10, 0.5, 2.3], [20, -0.4, 1.6], [30, 0, 2]], [0, 0, 0])                                   # openings wide enough
    assert L == pytest.approx(30, abs=1e-4) and q[:, 1].abs().max() < 0.01
    assert solve([0, 0, 2], [[10, 3, 2]], [0])[1] == pytest.approx(math.hypot(10, 3 - H), abs=1e-4)                     # edge of the opening
    q, L = solve([0, 0, 2], [[10, 4, 2], [20, 0, 2]], [0, 0])                                                           # there and back
    assert q[0, 1].item() == pytest.approx(4 - H, abs=1e-3)
    assert L == pytest.approx(math.hypot(10, 4 - H) + math.hypot(10, 4 - 2 * H), abs=1e-3)
    q, L = solve([0, 0, 0], [[10, 0, 3]], [0])                                                                          # climb
    assert L == pytest.approx(math.hypot(10, 3 - H), abs=1e-4)
    assert solve([0, 0, 2], [[10, 0, 2], [0, 0, -500]], [0, 1.0], 1)[1] == pytest.approx(10, abs=1e-4)                  # unused slot


def env(n=16, level=1.0, gates=6, k=0.0, auto=False, **kw):
    e = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0, k_path=k), TrackCfg(fixed_gates=gates), seed=1, auto_reset=auto)
    e.fixed_difficulty = level
    e.reset_mask(torch.ones(n, dtype=torch.bool))
    return e


def test_against_general_optimiser():
    e = env(6, gates=12)
    s = e.course.state
    _, L = path.course_line(e.course)
    u = torch.zeros(6, 12, 2, requires_grad=True)
    f = lambda: path.length(H * u.sin(), s.start_pos, s.gate_pos, s.gate_yaw, torch.zeros(6, dtype=torch.long), e.goal)
    u.data.uniform_(-0.5, 0.5)
    opt = torch.optim.Adam([u], lr=0.02)
    for _ in range(3000):
        opt.zero_grad()
        f().sum().backward()
        opt.step()
    assert torch.allclose(L, f().detach(), atol=0.02) and (L <= f().detach() + 1e-3).all()
    centres = path.length(torch.zeros(6, 12, 2), s.start_pos, s.gate_pos, s.gate_yaw, torch.zeros(6, dtype=torch.long), e.goal)
    assert (L < centres).all()
    assert (path.short_sighted(e.course) >= L - 1e-3).all()


def fly(e, pts, step=0.2, brake=False):
    """Drag the drones along polylines pts (N,K,3); returns the summed reward terms of the path and the last info."""
    N = e.n
    zero = torch.zeros(N, 3)
    quat = quat_from_euler(*torch.zeros(3, N))
    total, last, over = torch.zeros(N), [None] * N, torch.zeros(N, dtype=torch.bool)
    reward = e._path_reward
    def spy(ds):
        nonlocal total
        r = reward(ds)
        total = total + r * ~over
        return r
    e._path_reward = spy
    pos = pts[:, 0]
    for k in range(1, pts.shape[1]):
        m = math.ceil(float((pts[:, k] - pts[:, k - 1]).norm(dim=1).max()) / step)
        for i in range(1, m + 1):
            new = pts[:, k - 1] + (pts[:, k] - pts[:, k - 1]) * i / m
            def teleport(a, new=new, old=pos):
                e.sim.pos, e.sim.vel, e.sim.quat, e.sim.omega = new, zero, quat, zero
                e.sim.last_path = torch.stack((old, (old + new) / 2, new), 1)
            e.sim.step, pos = teleport, new
            over |= e.next_gate >= e.goal
            _, _, _, done, _, info = e.step(torch.zeros(N, 4))
            over |= info["crashed"] | info["missed"]
    return total, info


def test_flown_length_and_reward_telescope():
    e = env(16, level=0.0, k=2.0)        # no obstacles, gentle turns
    s = e.course.state
    line, short = path.course_line(e.course)
    n = len(s.gate_yaw[0])
    zero = torch.zeros(16, dtype=torch.long)
    beyond = lambda q: torch.cat((s.start_pos[:, None], q, q[:, -1:] + 0.5 * torch.stack((s.gate_yaw[:, -1:].cos(), s.gate_yaw[:, -1:].sin(), 0 * s.gate_yaw[:, -1:]), -1)), 1)
    total, info = fly(e, beyond(path.corners(line * 0.97, s.gate_pos, s.gate_yaw)))
    ok = info["gates"] == n
    assert ok.float().mean() > 0.8
    assert torch.allclose(info["flown"][ok], short[ok], rtol=2e-3)
    assert torch.allclose(total[ok], short[ok] - 2 * (info["flown"] - short)[ok], atol=0.03)
    # a detour that is flown to the end costs k_path per extra metre, no more and no less
    e = env(16, level=0.0, k=2.0)
    q = beyond(torch.zeros_like(s.gate_pos) + s.gate_pos)
    q = torch.cat((q[:, :2], q[:, 1:2] + (q[:, 2:3] - q[:, 1:2]) / 2 + torch.tensor([0, 0, 2.0]), q[:, 2:]), 1)
    total, info = fly(e, q)
    want = path.length(torch.zeros(16, n, 2), s.start_pos, s.gate_pos, s.gate_yaw, zero, e.goal)
    assert (info["gates"] == n).all() and (info["flown"] > want + 0.3).all()
    assert torch.allclose(total, short - 2 * (info["flown"] - short), atol=0.03)


def test_no_gain_from_stopping_or_crashing():
    """Path terms never pay for standing still, for flying back and forth, or for ending the flight sooner on the shortest path."""
    e = env(16, level=0.0, k=3.0)
    s = e.course.state
    d = s.gate_pos[:, 0] - s.start_pos
    stay = s.start_pos
    total, _ = fly(e, torch.stack((stay, stay + 0.3 * d, stay), 1))
    assert (total < -3.0 * 0.5 * d.norm(dim=1)).all()
    e = env(16, level=0.0, k=3.0)
    line, _ = path.course_line(e.course)
    r = []
    for frac in (0.3, 0.6, 0.9):
        e = env(16, level=0.0, k=3.0)
        r.append(fly(e, torch.stack((stay, stay + frac * (path.corners(line, s.gate_pos, s.gate_yaw)[:, 0] - stay)), 1))[0])
    assert (r[0] > 0).all() and (r[1] > r[0]).all() and (r[2] > r[1]).all()


def test_auto_reset_uses_the_line_of_the_new_layout():
    torch.manual_seed(0)
    e = RaceEnv(32, "cpu", EnvCfg(k_path=1.0, bank_size=64), TrackCfg(max_gates=5), seed=2)
    e.retry_prob = 0.5
    e.set_curriculum(1.0)
    for _ in range(250):
        e.step(torch.randn(32, 4))
    want = path.course_line(e.course)
    assert torch.allclose(path.length(e.line0, e.course.state.start_pos, e.course.state.gate_pos, e.course.state.gate_yaw,
                                      torch.zeros(32, dtype=torch.long), e.goal), want[1], atol=1e-3)
    assert (e.flown <= 40).all() and (e.to_go - want[1]).abs().median() < 8
