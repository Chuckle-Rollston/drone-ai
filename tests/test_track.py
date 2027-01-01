"""Long courses: layout rules, collision checks against brute force, observation window and episode accounting (CPU)."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.course import CourseState
from dronerl.env import EnvCfg, RaceEnv
from dronerl.mathutils import quat_from_euler
from dronerl.track import Track, TrackCfg

N = 300


@pytest.fixture(scope="module")
def track():
    t = Track(N, "cpu", TrackCfg(), seed=3)
    t.reset(torch.ones(N, dtype=torch.bool), torch.ones(N))
    return t


def env_at(level=1.0, n=64, auto_reset=False, seed=0, **cfg):
    e = RaceEnv(n, "cpu", EnvCfg(push_prob=0.0), TrackCfg(**cfg), seed=seed, auto_reset=auto_reset)
    e.fixed_difficulty = level
    e.reset_mask(torch.ones(n, dtype=torch.bool))
    return e


def test_gate_numbers():
    e = env_at(1.0, 400)
    assert set(e.goal.tolist()) == set(range(3, 13))
    assert (env_at(0.0).goal == 3).all()
    assert (env_at(1.0, fixed_gates=30).goal == 30).all()


def test_layout_rules(track):
    s, c = track.state, track.cfg
    for e in range(N):
        n = int(s.n_gates[e])
        g, y = s.gate_pos[e, :n], s.gate_yaw[e, :n]
        assert (g[:, :2].abs() < 80).all() and (g[:, 2] >= c.gate_z[0] - 1e-4).all() and (g[:, 2] <= c.gate_z[1] + 1e-4).all()
        d = g[1:, :2] - g[:-1, :2]
        L = d.norm(dim=1)
        assert (L > 9.99).all() and (L < 18.01).all()
        h = torch.atan2(d[:, 1], d[:, 0])
        wrap = lambda a: torch.atan2(a.sin(), a.cos()).abs()
        assert (wrap(y[1:] - h) < math.radians(45.1)).all() and (wrap(y[:-1] - h) < math.radians(45.1)).all()
        if n > 2:
            assert (torch.cdist(g[:, :2], g[:, :2]) + 99 * torch.eye(n)).min() > 7.9


def test_obstacles_clear_of_gates_start_and_each_other(track):
    s = track.state
    xy = torch.cat((s.cyl_xy, s.box_pos[..., :2]), 1)
    R = torch.cat((s.cyl_r, s.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((s.cyl_on, s.box_on), 1)
    gap = torch.cdist(xy, xy) - R[:, None] - R[:, :, None] + 99 * torch.eye(xy.shape[1])
    assert gap[on[:, None] & on[:, :, None]].min() > 1.19
    to_gate = torch.cdist(xy, s.gate_pos[..., :2]) - R[..., None]
    real = s.gate_pos[:, None, :, 2] > 0                                # unused gates are parked below ground
    assert to_gate[on[..., None] & real].min() > 2.1
    assert ((xy - s.start_pos[:, None, :2]).norm(dim=-1) - R)[on].min() > 1.5
    legs = s.n_gates - 1
    assert 1.8 < (on.sum(1) / legs).mean() < 3.2                        # dense enough to matter


def test_no_obstacles_at_difficulty_0():
    s = env_at(0.0).course.state
    assert not s.cyl_on.any() and not s.box_on.any()


@pytest.fixture(scope="module")
def dense():
    t = Track(N, "cpu", TrackCfg(leg_cyl=5, leg_box=2, gap_share=0.2), seed=8)
    t.reset(torch.ones(N, dtype=torch.bool), torch.ones(N))
    return t


@pytest.mark.parametrize("which", ["track", "dense"])
def test_check_matches_brute_force(which, request):
    """Picking the nearest objects first must not miss a contact: compare with a check against everything."""
    track = request.getfixturevalue(which)
    C, B = track.cfg.leg_cyl, track.cfg.leg_box
    s, gen = track.state, torch.Generator().manual_seed(0)
    zero = torch.zeros(N, dtype=torch.long)
    full = CourseState(**{k: getattr(s, k) for k in CourseState.__dataclass_fields__})
    hits = passes = 0
    for it in range(300):
        ng = (torch.rand(N, generator=gen) * (s.n_gates + 1)).long()
        kind = it % 3
        pick = (torch.rand(N, generator=gen) * s.n_gates).long()
        i = torch.arange(N)
        if kind == 0:
            p0 = s.gate_pos[i, pick]
        elif kind == 1:
            c = pick * C + it // 3 % C
            p0 = torch.cat((s.cyl_xy[i, c], torch.rand(N, 1, generator=gen) * 4 + 0.5), 1)
        else:
            p0 = s.box_pos[i, pick * B + it // 3 % B]
        a = p0 + torch.randn(N, 3, generator=gen) * 0.6
        path = torch.stack((a, a + torch.randn(N, 3, generator=gen) * 0.07, a + torch.randn(N, 3, generator=gen) * 0.14), 1)
        o = track.check(path, ng)
        g, h = torch.minimum(ng, s.n_gates - 1), (ng - 1).clamp(min=0)
        b = track._check(path, full, g, h, ng < s.n_gates, ng >= 1)
        for k in o:
            assert torch.equal(o[k], b[k]), k
        hits += int(o["crashed"].sum())
        passes += int(o["passed"].sum())
    assert hits > 10000 and passes > 50


def test_gates_count_in_order_to_the_finish():
    e = env_at(0.0, 16, fixed_gates=5)
    s = e.course.state
    z = torch.zeros(16)
    for k in range(5):
        y = s.gate_yaw[:, k]
        d = torch.stack([y.cos(), y.sin(), z], 1)
        e.sim.reset(torch.ones(16, dtype=torch.bool), s.gate_pos[:, k] - 0.04 * d, 8 * d, quat_from_euler(z, z, y))
        _, _, r, _, _, info = e.step(torch.zeros(16, 4))
        assert info["passed"].all() and (e.next_gate == k + 1).all() and (r > 9).all()
        assert (e.lap > 0).all() == (k == 4)
    assert (e.since_g2 > 0).all()


def test_skipping_a_gate_is_a_miss():
    e = env_at(0.0, 16, fixed_gates=5)
    s, z = e.course.state, torch.zeros(16)
    y = s.gate_yaw[:, 2]
    d = torch.stack([y.cos(), y.sin(), z], 1)
    e.sim.reset(torch.ones(16, dtype=torch.bool), s.gate_pos[:, 2] - 0.04 * d, 8 * d, quat_from_euler(z, z, y))
    e.next_gate = torch.ones(16, dtype=torch.long)
    _, _, _, done, _, info = e.step(torch.zeros(16, 4))
    assert info["missed"].all() and done.all()


def test_observation_does_not_depend_on_where_the_course_points():
    """Turn and shift a whole course: the observation must stay the same."""
    e = env_at(1.0, 32)
    e.next_gate = (torch.rand(32) * (e.goal + 1)).long()
    obs, priv = e.observe()
    s, th = e.course.state, 1.1
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    off = torch.tensor([7.0, -3.0])
    mv = lambda p: torch.cat((p[..., :2] @ R.T + off, p[..., 2:]), -1)
    s.gate_pos, s.box_pos, s.start_pos, s.cyl_xy = mv(s.gate_pos), mv(s.box_pos), mv(s.start_pos), mv(s.cyl_xy)
    s.gate_yaw, s.box_yaw = s.gate_yaw + th, s.box_yaw + th
    from dronerl.mathutils import quat_mul
    q = quat_from_euler(torch.zeros(32), torch.zeros(32), torch.full((32,), th))
    e.sim.pos, e.sim.quat = mv(e.sim.pos), quat_mul(q, e.sim.quat)
    e.sim.vel = torch.cat((e.sim.vel[:, :2] @ R.T, e.sim.vel[:, 2:]), 1)
    obs2, _ = e.observe()
    torch.testing.assert_close(obs, obs2, atol=2e-4, rtol=0)


def test_window_holds_the_current_and_next_leg(track):
    s = track.state
    for g in (0, 2):
        w = track.window(torch.full((N,), g))
        for e in range(N):
            n = int(s.n_gates[e])
            if g < n - 1:
                assert torch.equal(w.cyl_on[e], torch.cat((s.cyl_on[e, 2 * g + 2:2 * g + 4], s.cyl_on[e, 2 * g:2 * g + 2])))
                assert torch.equal(w.box_pos[e, 0], s.box_pos[e, g + 1])
            elif g == n - 1:
                assert torch.equal(w.cyl_on[e, :2], s.cyl_on[e, 2 * g:2 * g + 2]) and not w.cyl_on[e, 2:].any()


def test_dense_obstacles_rules_and_count(dense):
    """Dense legs (5 cylinder and 2 box slots): the clearance rules hold between all obstacles (brute force over every pair),
    legs after the first hold about twice the default number, and masked resets keep other envs bit for bit."""
    s = dense.state
    assert s.cyl_r.shape[1] == 5 * s.gate_yaw.shape[1] and s.box_yaw.shape[1] == 2 * s.gate_yaw.shape[1]
    xy = torch.cat((s.cyl_xy, s.box_pos[..., :2]), 1)
    R = torch.cat((s.cyl_r, s.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((s.cyl_on, s.box_on), 1)
    gap = torch.cdist(xy, xy) - R[:, None] - R[:, :, None] + 99 * torch.eye(xy.shape[1])
    near = gap[on[:, None] & on[:, :, None]]
    assert near.min() > 1.19
    to_gate = torch.cdist(xy, s.gate_pos[..., :2]) - R[..., None]
    assert to_gate[on[..., None] & (s.gate_pos[:, None, :, 2] > 0)].min() > 2.1
    per = on.sum(1).float() / (s.n_gates - 1)
    assert 4.5 < per.mean() < 7.5
    before = {k: v.clone() for k, v in vars(s).items()}
    mask = torch.zeros(N, dtype=torch.bool)
    mask[::4] = True
    dense.reset(mask, torch.ones(N))
    for k, v in vars(dense.state).items():
        assert torch.equal(v[~mask], before[k][~mask]), k
        setattr(dense.state, k, before[k])


def test_dense_window_shows_the_nearest_per_leg_in_slot_order():
    """Hand geometry: one leg of 4 cylinder slots (r 0.2) at known distances from the drone; the window holds the two nearest,
    in slot order, and their observation matches; a switched-off slot is never picked while two are on."""
    t = Track(1, "cpu", TrackCfg(leg_cyl=4, leg_box=1, fixed_gates=3), seed=0)
    s = t.state
    s.n_gates[:] = 3
    s.gate_pos[0] = torch.tensor([[10.0, 0, 2], [20.0, 0, 2], [30.0, 0, 2]])
    s.cyl_on[:] = False
    s.box_on[:] = False
    s.cyl_r[:] = 0.2
    xs = {4: 13.0, 5: 18.0, 6: 14.0, 7: 16.0}                  # leg 1 (gate 0 -> gate 1), drone at x = 12
    for k, x in xs.items():
        s.cyl_xy[0, k] = torch.tensor([x, 2.0])
        s.cyl_on[0, k] = True
    w = t.window(torch.tensor([1]), torch.tensor([[12.0, 0.0, 2.0]]))
    # current leg -> window slots 2, 3: nearest are slots 4 (x 13) and 6 (x 14), kept in slot order
    assert w.cyl_xy[0, 2].tolist() == [13.0, 2.0] and w.cyl_xy[0, 3].tolist() == [14.0, 2.0]
    s.cyl_on[0, 6] = False
    w = t.window(torch.tensor([1]), torch.tensor([[12.0, 0.0, 2.0]]))
    assert w.cyl_xy[0, 2].tolist() == [13.0, 2.0] and w.cyl_xy[0, 3].tolist() == [16.0, 2.0] and bool(w.cyl_on[0, 2:].all())
    # nearer to the far end, the far ones come in
    w = t.window(torch.tensor([1]), torch.tensor([[19.0, 0.0, 2.0]]))
    assert w.cyl_xy[0, 2].tolist() == [18.0, 2.0] and w.cyl_xy[0, 3].tolist() == [16.0, 2.0]      # slots 5 and 7


def test_bank_resets_keep_level_and_other_envs():
    e = RaceEnv(64, "cpu", EnvCfg(bank_size=512), TrackCfg(), seed=1)
    e.set_curriculum(0.6)
    e.reset_mask(torch.ones(64, dtype=torch.bool))
    assert e.level.max() <= 0.6 and 10 < (e.level > 0.5999).sum() < 60
    before = e.course.state.gate_pos.clone()
    m = torch.arange(64) < 8
    e.reset_mask(m)
    assert torch.equal(before[8:], e.course.state.gate_pos[8:]) and not torch.equal(before[:8], e.course.state.gate_pos[:8])
    for _ in range(5):
        e.step(torch.zeros(64, 4))
    assert torch.isfinite(e.observe()[0]).all()
