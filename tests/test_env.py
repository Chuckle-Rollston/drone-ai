"""Regression tests of RaceEnv: reward, termination, accounting, resets and observation frames (CPU)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.env import HIST, EnvCfg, RaceEnv
from dronerl.mathutils import quat_from_euler, quat_rotate, quat_rotate_inv

PROGRESS_ONLY = dict(r_gate=0.0, r_finish=0.0, r_time=0.0, r_crash=0.0, k_brake=0.0, k_smooth=0.0, k_rate=0.0, k_view=0.0)


def make(n=16, level=0.0, auto_reset=False, seed=0, **cfg):
    env = RaceEnv(n, "cpu", EnvCfg(**cfg), seed=seed, auto_reset=auto_reset)
    env.fixed_difficulty = level
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    return env


def hover(env):
    """Levelling controller that holds the position env had when `env.home` was set."""
    s = env.sim
    acc = 2.0 * (env.home - s.pos) - 2.5 * s.vel
    acc[:, 2] += 9.81
    mag = acc.norm(dim=1)
    up = quat_rotate_inv(s.quat, acc / mag[:, None])
    thrust = (s.hover_action() + 1) * mag / 9.81 - 1
    return torch.stack([thrust, -up[:, 1] * 8 / 12, up[:, 0] * 8 / 12, torch.zeros_like(thrust)], 1)


def place(env, gate, offset, speed, next_gate):
    """Teleport every env to `offset` metres along the axis of `gate`, flying through it at `speed`."""
    st = env.course.state
    yaw = st.gate_yaw[:, gate]
    d = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], 1)
    zero = torch.zeros_like(yaw)
    env.sim.reset(torch.ones(env.n, dtype=torch.bool), st.gate_pos[:, gate] + offset * d, speed * d, quat_from_euler(zero, zero, yaw))
    env.next_gate = torch.full_like(env.next_gate, next_gate)


def hover_action(env):
    a = torch.zeros(env.n, 4)
    a[:, 0] = env.sim.hover_action()
    return a


def test_progress_telescopes():
    env = make(32, level=1.0, **PROGRESS_ONLY)
    gate = env.course.state.gate_pos[:, 0].clone()
    d0 = (gate - env.sim.pos).norm(dim=1)
    total, live = torch.zeros(32), torch.ones(32, dtype=torch.bool)
    end = env.sim.pos.clone()
    for _ in range(40):
        _, _, r, done, _, _ = env.step(hover_action(env) + 0.3 * torch.randn(32, 4))
        total += r * live
        end = torch.where(live[:, None], env.sim.pos, end)
        live &= ~done
    assert (env.next_gate == 0).all()
    torch.testing.assert_close(total, d0 - (gate - end).norm(dim=1), atol=1e-4, rtol=0)


def test_progress_switches_target_after_gate_1():
    env = make(**PROGRESS_ONLY)
    place(env, 0, -0.04, 8.0, 0)
    g1, g2 = env.course.state.gate_pos.unbind(1)
    p0 = env.sim.pos
    _, _, r, _, _, info = env.step(hover_action(env))
    p1 = env.sim.pos
    assert info["passed"].all() and (env.next_gate == 1).all()
    torch.testing.assert_close(r, (g1 - p0).norm(dim=1) - (g1 - p1).norm(dim=1), atol=1e-5, rtol=0)
    _, _, r, _, _, _ = env.step(hover_action(env))
    torch.testing.assert_close(r, (g2 - p1).norm(dim=1) - (g2 - env.sim.pos).norm(dim=1), atol=1e-5, rtol=0)


def episode_return(env, policy, gamma):
    total, live, w = torch.zeros(env.n), torch.ones(env.n, dtype=torch.bool), 1.0
    crashed, timeout = torch.zeros_like(live), torch.zeros_like(live)
    for _ in range(env.cfg.max_steps):
        _, _, r, done, _, info = env.step(policy(env))
        total += w * r * live
        crashed |= info["crashed"] & live
        timeout |= info["timeout"] & live
        live &= ~done
        w *= gamma
    assert not live.any()
    return total, crashed, timeout


@pytest.mark.parametrize("gamma", [1.0, 0.995])
def test_crashing_at_once_is_worse_than_smooth_hover(gamma):
    """Smooth flight only: the action-noise cost is not covered by the r_time < r_crash margin."""
    a, b = make(seed=3), make(seed=3)
    a.home = a.sim.pos.clone()
    alive, _, timeout = episode_return(a, hover, gamma)
    dead, crashed, _ = episode_return(b, lambda e: torch.tensor([-1.0, 0, 0, 0]).expand(e.n, 4), gamma)
    assert timeout.all() and crashed.all()
    assert (dead < alive).all()


def test_success_needs_gate_2_then_a_controlled_stop():
    env = make(push_prob=0.0)
    place(env, 1, -0.04, 8.0, 1)
    st = env.course.state
    yaw = st.gate_yaw[:, 1]
    env.home = st.gate_pos[:, 1] + 5 * torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], 1)
    live, won = torch.ones(env.n, dtype=torch.bool), torch.zeros(env.n, dtype=torch.bool)
    for t in range(400):
        _, _, r, done, _, info = env.step(hover_action(env) if t == 0 else hover(env))
        if t == 0:
            assert info["passed"].all() and not done.any() and (r > env.cfg.r_gate - 1).all()
            lap = info["lap"].clone()
        new = info["success"] & live
        if new.any():
            assert t + 1 >= env.cfg.finish_steps and (env.sim.vel[new].norm(dim=1) < env.cfg.finish_speed).all()
        won |= new
        live &= ~done
    assert won.all()
    torch.testing.assert_close(info["lap"], lap)
    torch.testing.assert_close(lap, torch.full_like(lap, env.cfg.dt))


def test_diving_through_gate_2_is_never_success():
    """The exploit the first policies found: fast through gate 2 with no recovery, crashing a moment later."""
    env = make(push_prob=0.0)
    place(env, 1, -0.04, 18.0, 1)
    live = torch.ones(env.n, dtype=torch.bool)
    for _ in range(400):
        a = hover_action(env)
        a[:, 0] = -1.0
        _, _, _, done, _, info = env.step(a)
        assert not (info["success"] & live).any()
        live &= ~done
    assert not live.any() and (env.next_gate == 2).all()


def test_crash_after_gate_2_is_not_success():
    env = make()
    place(env, 1, 0.5, 8.0, 2)
    env.sim.pos = env.sim.pos * torch.tensor([1.0, 1.0, 0.0]) + torch.tensor([0.0, 0.0, 0.1])
    _, _, r, done, _, info = env.step(hover_action(env))
    assert info["crashed"].all() and done.all() and not info["success"].any() and (r < 0).all()
    s = env.pop_stats()
    assert s["gate2"] == 1 and s["success"] == 0 and s["crash"] == 1


def test_episode_accounting():
    env = make(64, level=1.0, auto_reset=True, max_steps=100)
    tot = dict.fromkeys(("episodes", "success", "crash", "miss", "timeout", "len", "ret"), 0.0)
    ret, length = torch.zeros(64), torch.zeros(64)
    torch.manual_seed(0)
    for _ in range(300):
        _, _, r, done, timeout, info = env.step(hover_action(env) + torch.randn(64, 4) * 0.5)
        ret, length = ret + r, length + 1
        ends = torch.stack([info["success"], info["crashed"], info["missed"], info["timeout"]]).long().sum(0)
        assert torch.equal(ends, done.long())       # exactly one cause per finished episode
        assert torch.equal(timeout, info["timeout"])
        assert torch.equal(info["steps"][done].float(), length[done])
        for k, v in (("episodes", done), ("success", info["success"]), ("crash", info["crashed"]), ("miss", info["missed"]), ("timeout", timeout)):
            tot[k] += v.sum().item()
        tot["len"] += length[done].sum().item()
        tot["ret"] += ret[done].sum().item()
        ret, length = ret * ~done, length * ~done
    s, n = env.pop_stats(), tot["episodes"]
    assert tot["crash"] > 0 and tot["timeout"] > 0 and s["episodes"] == n
    for k in ("success", "crash", "miss", "timeout"):
        assert s[k] == pytest.approx(tot[k] / n)
    assert s["ep_len"] == pytest.approx(tot["len"] / n, rel=1e-5)
    assert s["ret"] == pytest.approx(tot["ret"] / n, rel=1e-3)
    assert env.pop_stats()["episodes"] == 0


def test_auto_reset_is_clean_and_isolated():
    env = make(8, auto_reset=True)
    for _ in range(10):
        env.step(hover_action(env) + 0.1)
    env.next_gate[:4] = 1
    env.sim.pos = env.sim.pos.clone()
    env.sim.pos[:4, 2] = 0.05                       # on the ground: crash
    layout = env.course.state.gate_pos.clone()
    a = hover_action(env) + 0.2
    obs, _, rew, done, _, info = env.step(a)
    assert done.tolist() == [True] * 4 + [False] * 4
    assert (rew[:4] < -env.cfg.r_crash + 3).all()   # the reward belongs to the finished episode
    assert (info["steps"] == 11).all()
    for x in (env.steps, env.next_gate, env.since_g2, env.ret, env.lap, env.top_speed):
        assert (x[:4] == 0).all()
    assert (env.steps[4:] == 11).all()
    torch.testing.assert_close(env.sim.pos[:4], env.course.state.start_pos[:4])
    assert (env.course.state.gate_pos[:4] != layout[:4]).any(1).all()
    assert torch.equal(env.course.state.gate_pos[4:], layout[4:])
    fresh = torch.zeros(4, 4)
    fresh[:, 0] = env.sim.hover_action()[:4]
    torch.testing.assert_close(env.hist[:4], fresh[:, None].expand(-1, HIST, -1))
    torch.testing.assert_close(env.hist[4:, 0], a[4:].clamp(-1, 1))
    torch.testing.assert_close(obs[:, :3] * 10, env.sim.pos)     # returned observation is post-reset


@pytest.mark.parametrize("next_gate", [0, 1, 2])
def test_corner_observations_are_body_frame(next_gate):
    env = make(64, level=1.0, seed=1)
    for _ in range(15):
        env.step(hover_action(env) + 0.4 * torch.randn(64, 4))
    env.next_gate = torch.full_like(env.next_gate, next_gate)
    obs, _ = env.observe()
    start = 3 + 3 + 9 + 3 + 4 + 4 * HIST
    got = obs[:, start:start + 24].reshape(64, 2, 4, 3) * 10
    st, h = env.course.state, env.course.cfg.gate_half
    for slot in range(2):
        g = next_gate + slot
        yaw = st.gate_yaw[:, min(g, 1)]
        ahead = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], 1)
        centre = st.gate_pos[:, min(g, 1)] + ahead * {0: 0.0, 1: 0.0, 2: env.cfg.virtual_dist, 3: env.cfg.virtual_dist + 2}[g]
        gate_q = quat_from_euler(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        for k, (y, z) in enumerate([(h, h), (-h, h), (-h, -h), (h, -h)]):
            world = centre + quat_rotate(gate_q, torch.tensor([0.0, y, z]).expand(64, 3))
            torch.testing.assert_close(got[:, slot, k], quat_rotate_inv(env.sim.quat, world - env.sim.pos), atol=2e-5, rtol=0)


def test_timeout_charge():
    rews = []
    for r_timeout in (0.0, 7.0):
        env = make(4, max_steps=5, r_timeout=r_timeout, push_prob=0.0)
        for _ in range(5):
            _, _, r, done, timeout, _ = env.step(hover_action(env))
        assert timeout.all() and done.all()
        rews.append(r)
    torch.testing.assert_close(rews[0] - rews[1], torch.full((4,), 7.0))
