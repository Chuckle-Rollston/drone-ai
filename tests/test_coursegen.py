"""Course generator 2 and moving obstacles (CPU). Expected values come from independent checks: a grid flood fill for
solvability, brute-force distances for clearances and contacts, hand-built layouts, and the configured mixes."""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.coursegen import gate_tube_blocked, validate
from dronerl.course import CourseState
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import MovingTrackState, Track, TrackCfg, TrackState, motion_at

N = 400
CFG = dict(gen=1, leg_cyl=5, leg_box=2)


@pytest.fixture(scope="module")
def gen2():
    t = Track(N, "cpu", TrackCfg(**CFG), seed=5)
    t.reset(torch.ones(N, dtype=torch.bool), torch.ones(N))
    return t


@pytest.fixture(scope="module")
def moving():
    t = Track(N, "cpu", TrackCfg(**CFG, move_share=1.0), seed=6)
    t.reset(torch.ones(N, dtype=torch.bool), torch.ones(N))
    return t


def obstacles(st):
    xy = torch.cat((st.cyl_xy, st.box_pos[..., :2]), 1)
    R = torch.cat((st.cyl_r, st.box_half[..., :2].norm(dim=-1)), 1)
    on = torch.cat((st.cyl_on, st.box_on), 1)
    zlo = torch.cat((torch.zeros_like(st.cyl_h), st.box_pos[..., 2] - st.box_half[..., 2]), 1)
    zhi = torch.cat((st.cyl_h, st.box_pos[..., 2] + st.box_half[..., 2]), 1)
    return xy, R, on, zlo, zhi


def test_defaults_unchanged_type_and_size():
    e = RaceEnv(16, "cpu", EnvCfg(), TrackCfg(), seed=0, auto_reset=False)
    assert type(e.course.state) is TrackState and not e.course.moving
    e2 = RaceEnv(16, "cpu", EnvCfg(priv_obst_vel=True), TrackCfg(), seed=0, auto_reset=False)
    assert e2.obs_dim == e.obs_dim and e2.priv_dim == e.priv_dim + 18
    o1, _ = e.observe()
    o2, _ = e2.observe()
    assert torch.equal(o1, o2)                       # the actor's input is the same with the critic's velocity columns on


def test_density_mix_matches_config():
    cfg = TrackCfg(**CFG)
    t = Track(2000, "cpu", cfg, seed=9)
    dens = t.gen_stats["info"]["density"]           # the Track was built at difficulty 0: classes drawn, obstacles not
    t.reset(torch.ones(2000, dtype=torch.bool), torch.ones(2000))
    dens = t.gen_stats["info"]["density"]
    share = torch.bincount(dens, minlength=4).float() / 2000
    want = torch.tensor(cfg.density_mix)
    assert ((share - want).abs() < 3 * (want * (1 - want) / 2000).sqrt() + 1e-3).all(), share
    st = t.state
    per_leg = torch.cat((st.cyl_on, st.box_on), 1).sum(1).float() / (st.n_gates - 1)
    means = [per_leg[dens == k].mean().item() for k in range(4)]
    assert means[0] == 0.0
    assert 0.5 < means[1] < means[2] < means[3] and means[3] > 4.5, means


def test_gate_heights_and_both_turn_directions(gen2):
    st = gen2.state
    real = torch.arange(st.gate_yaw.shape[1])[None] < st.n_gates[:, None]
    z = st.gate_pos[..., 2][real]
    assert z.min() >= 1.0 - 1e-5 and z.max() <= 5.5 + 1e-5 and z.max() > 4.5
    g = st.gate_pos[..., :2]
    d = g[:, 1:] - g[:, :-1]
    h = torch.atan2(d[..., 1], d[..., 0])
    turn = torch.atan2((h[:, 1:] - h[:, :-1]).sin(), (h[:, 1:] - h[:, :-1]).cos())
    ok = real[:, 2:]
    t = turn[ok]
    assert (t > math.radians(60)).sum() > 50 and (t < -math.radians(60)).sum() > 50      # hairpin halves both ways
    L = d.norm(dim=-1)[real[:, 1:]]
    assert L.max() > 25 and L.min() < 10                                                   # long straights and short connectors
    dz = (st.gate_pos[:, 1:, 2] - st.gate_pos[:, :-1, 2])[real[:, 1:]]
    assert (dz.abs() <= 0.25 * L + 1e-4).all() and (dz > 1).any() and (dz < -1).any()


def test_static_clearances(gen2):
    st, c = gen2.state, gen2.cfg
    xy, R, on, _, _ = obstacles(st)
    gap = torch.cdist(xy, xy) - R[:, None] - R[:, :, None] + 99 * torch.eye(xy.shape[1])
    assert gap[on[:, None] & on[:, :, None]].min() > c.min_gap - 1e-3
    real = st.gate_pos[:, None, :, 2] > 0
    to_gate = torch.cdist(xy, st.gate_pos[..., :2]) - R[..., None]
    assert to_gate[on[..., None] & real].min() > c.gate_half + c.gate_border + c.min_gap - 1e-3
    assert ((xy - st.start_pos[:, None, :2]).norm(dim=-1) - R)[on].min() > c.start_clear - 0.3 * math.sqrt(2) - 1e-3   # start jittered after placement


def flood_reachable(st, e, k, obst, res=0.2, r=0.17):
    """Independent solvability check of leg k of course e: 4-connected flood fill on a plan-view grid from the leg's start to
    the next gate's centre, every obstacle whose height range meets the leg's heights grown by the drone radius."""
    xy, R, on, zlo, zhi = obst
    a = st.start_pos[e, :2] if k == 0 else st.gate_pos[e, k - 1, :2]
    b = st.gate_pos[e, k, :2]
    za = st.start_pos[e, 2] if k == 0 else st.gate_pos[e, k - 1, 2]
    zb = st.gate_pos[e, k, 2]
    lo, hi = torch.minimum(a, b) - 8, torch.maximum(a, b) + 8
    nx, ny = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    gx = lo[0] + res * torch.arange(nx)
    gy = lo[1] + res * torch.arange(ny)
    P = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1)                       # (nx,ny,2)
    use = on[e] & (zlo[e] < max(za, zb) + r) & (zhi[e] > min(za, zb) - r)
    free = torch.ones(nx, ny, dtype=torch.bool)
    for j in torch.where(use)[0]:
        free &= (P - xy[e, j]).norm(dim=-1) > R[e, j] + r
    idx = lambda p: (int(round(float((p[0] - lo[0]) / res))), int(round(float((p[1] - lo[1]) / res))))
    reach = torch.zeros(nx, ny)
    i0, i1 = idx(a), idx(b)
    if not free[i0] or not free[i1]:
        return False
    reach[i0] = 1
    kern = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
    for _ in range(4 * (nx + ny)):
        new = (F.conv2d(reach[None, None], kern, padding=1)[0, 0] > 0).float() * free
        if reach[i1] > 0 or torch.equal(new, reach):
            break
        reach = new
    return bool(reach[i1] > 0)


def test_every_layout_is_solvable_by_independent_flood_fill(gen2):
    st = gen2.state
    obst = obstacles(st)
    dens = gen2.gen_stats["info"]["density"]
    picked = torch.where(dens == 3)[0][:12].tolist() + torch.where(dens == 2)[0][:6].tolist()
    legs = 0
    for e in picked:
        for k in range(int(st.n_gates[e])):
            assert flood_reachable(st, e, k, obst), (e, k)
            legs += 1
    assert legs > 80


def test_validation_rejects_blocked_layouts(gen2):
    st = TrackState(**{k: v[:4].clone() for k, v in vars(gen2.state).items()})
    cfg = gen2.cfg
    ok, _ = validate(st, cfg)
    assert ok.all() and not gate_tube_blocked(st, cfg).any()
    # course 0: a pole in front of gate 2, on its axis 1.5 m out
    g, y = st.gate_pos[0, 1], st.gate_yaw[0, 1]
    st.cyl_xy[0, 0] = g[:2] - 1.5 * torch.stack((y.cos(), y.sin()))
    st.cyl_r[0, 0], st.cyl_h[0, 0], st.cyl_on[0, 0] = 0.2, 8.0, True
    # course 1: leg 0's five pole slots as a closed ring (radius 0.8 m, poles r 0.35 m, 0.30 m apart: narrower than the
    # drone) round the start, so no route exists, though no gate is touched
    st.cyl_on[1, :5] = True
    th = torch.arange(5) * (2 * math.pi / 5)
    st.cyl_xy[1, :5] = st.start_pos[1, :2] + 0.8 * torch.stack((th.cos(), th.sin()), 1)
    st.cyl_r[1, :5], st.cyl_h[1, :5] = 0.35, 8.0
    st.box_on[1, :2] = False
    ok, ref = validate(st, cfg)
    assert gate_tube_blocked(st, cfg).tolist() == [True, False, False, False]
    assert ok.tolist() == [False, False, True, True] and int(ref["blocked"][1]) >= 1


def times_grid():
    return torch.linspace(0, 30, 301)


def test_moving_obstacles_never_break_the_static_rules(moving):
    st, c = moving.state, moving.cfg
    assert isinstance(st, MovingTrackState)
    mv = torch.cat((st.cyl_mv, st.box_mv), 1)
    cen = torch.cat((st.cyl_c, st.box_c), 1)
    _, R, on, _, _ = obstacles(st)
    amp, w = mv[..., :2].norm(dim=-1), mv[..., 2]
    m = amp > 0
    assert m[on].float().mean() > 0.25                                  # a good share actually moves
    speed = amp * w
    assert speed[m].min() >= c.move_speed[0] - 1e-4 and speed[m].max() <= c.move_speed[1] + 1e-4
    assert amp[m].min() >= c.move_amp[0] - 1e-4 and amp[m].max() <= c.move_amp[1] + 1e-4
    real = st.gate_pos[:, None, :, 2] > 0
    yaw = st.gate_yaw
    lo, hi = torch.tensor(c.bounds_lo[:2]), torch.tensor(c.bounds_hi[:2])
    for t in times_grid():
        xy = cen + mv[..., :2] * torch.sin(w * t + mv[..., 3])[..., None]       # independent of motion_at
        gap = torch.cdist(xy, xy) - R[:, None] - R[:, :, None] + 99 * torch.eye(xy.shape[1])
        assert gap[on[:, None] & on[:, :, None]].min() > c.min_gap - 1e-3, float(t)
        rel = xy[:, :, None] - st.gate_pos[:, None, :, :2]
        gx = rel[..., 0] * yaw.cos()[:, None] + rel[..., 1] * yaw.sin()[:, None]
        gy = rel[..., 1] * yaw.cos()[:, None] - rel[..., 0] * yaw.sin()[:, None]
        # keep-out: within corridor_half + R of the gate's axis from move_keep metres before to move_keep after the gate
        over = torch.relu(gx.abs() - c.move_keep)
        out = over * over + gy * gy >= (c.corridor_half + R[..., None] - 1e-3) ** 2
        assert (out | ~(on[..., None] & real) | ~m[..., None]).all(), float(t)
        assert ((xy - R[..., None] >= lo) & (xy + R[..., None] <= hi))[on].all()


def test_velocity_is_the_derivative_of_position(moving):
    st = moving.state
    t = torch.full((N,), 3.7)
    x0, v = motion_at(st.cyl_c, st.cyl_mv, t[:, None])
    x1, _ = motion_at(st.cyl_c.double(), st.cyl_mv.double(), t[:, None].double() + 1e-4)
    xm, _ = motion_at(st.cyl_c.double(), st.cyl_mv.double(), t[:, None].double() - 1e-4)
    assert torch.allclose(((x1 - xm) / 2e-4).float(), v, atol=1e-4)


def test_moving_check_matches_brute_force(moving):
    """Contacts with moving obstacles: Track.check (obstacles at every sweep sample time) against a brute force that samples
    each step 2000 times and puts drone and obstacles at the same instant. Envs within 2 mm of touching are not judged."""
    st = moving.state
    gen = torch.Generator().manual_seed(1)
    r = moving.cfg.drone_radius
    C, B = moving.cfg.leg_cyl, moving.cfg.leg_box
    mvc = st.cyl_mv[..., :2].norm(dim=-1) > 0
    judged = hits = 0
    for it in range(40):
        t0 = torch.rand(N, generator=gen) * 20
        moving.advance(t0)
        i = torch.arange(N)
        # aim at a moving cylinder where there is one
        score = mvc.float() + torch.rand(mvc.shape, generator=gen) * 0.5
        j = score.argmax(1)
        p0 = torch.cat((st.cyl_xy[i, j], torch.rand(N, 1, generator=gen) * 2 + 0.5), 1)
        a = p0 + torch.randn(N, 3, generator=gen) * 0.5
        v = torch.randn(N, 3, generator=gen) * 8
        K = 6
        tau = torch.linspace(0, 1, K)
        path = a[:, None] + 0.01 * tau[None, :, None] * v[:, None] + 0.003 * torch.randn(N, K, 3, generator=gen)
        ng = torch.full((N,), 99)                                       # every gate behind: only crashes count
        ng = torch.minimum(ng, st.n_gates)
        o = moving.check(path, ng, t0=t0, dt=0.01)
        # brute force over every cylinder and box of the course
        M = 2000
        s = torch.linspace(0, 1, M)
        seg = (s * (K - 1)).clamp(max=K - 1 - 1e-6)
        k0 = seg.long()
        f = (seg - k0)[None, :, None]
        P = path[:, k0] + f * (path[:, k0 + 1] - path[:, k0])                # (N,M,3)
        tt = (t0[:, None] + 0.01 * s[None])[..., None]                      # (N,M,1)
        cxy = st.cyl_c[:, None] + st.cyl_mv[:, None, :, :2] * torch.sin(st.cyl_mv[:, None, :, 2] * tt + st.cyl_mv[:, None, :, 3])[..., None]
        rho = (P[:, :, None, :2] - cxy).norm(dim=-1) - st.cyl_r[:, None]
        dz = torch.relu(P[:, :, None, 2] - st.cyl_h[:, None])
        dc = torch.sqrt(torch.relu(rho) ** 2 + dz ** 2) + torch.where(rho < 0, rho, 0.0) * (dz == 0)
        dc = torch.where(st.cyl_on[:, None], dc, 1e9).flatten(1).amin(1)
        bxy = st.box_c[:, None] + st.box_mv[:, None, :, :2] * torch.sin(st.box_mv[:, None, :, 2] * tt + st.box_mv[:, None, :, 3])[..., None]
        rel = torch.cat((P[:, :, None, :2] - bxy, P[:, :, None, 2:] - st.box_pos[:, None, :, 2:]), -1)
        cb, sb = st.box_yaw.cos()[:, None], st.box_yaw.sin()[:, None]
        loc = torch.stack((rel[..., 0] * cb + rel[..., 1] * sb, rel[..., 1] * cb - rel[..., 0] * sb, rel[..., 2]), -1)
        q = torch.relu(loc.abs() - st.box_half[:, None])
        db = torch.where(st.box_on[:, None], q.norm(dim=-1), 1e9).flatten(1).amin(1)
        dmin = torch.minimum(dc, db)
        brute = dmin <= r
        clear = (dmin - r).abs() > 2e-3
        got = (o["reason"] == 2) | (o["reason"] == 3)
        other = o["crashed"] & ~got                                     # frames, ground, walls: not judged here
        sel = clear & ~other
        assert torch.equal(got[sel], brute[sel]), it
        judged += int(sel.sum())
        hits += int(brute[sel].sum())
    moving.advance(torch.zeros(N))
    assert judged > 10000 and hits > 2000


def test_moving_env_masked_reset_and_snapshot():
    e = RaceEnv(32, "cpu", EnvCfg(push_prob=0.0, priv_obst_vel=True), TrackCfg(**CFG, move_share=1.0), seed=2, auto_reset=False)
    e.fixed_difficulty = 1.0
    e.reset_mask(torch.ones(32, dtype=torch.bool))
    a = torch.zeros(32, 4)
    a[:, 0] = e.sim.hover_action()
    for _ in range(50):
        e.step(a)
    st = e.course.state
    x50 = st.cyl_xy.clone()
    assert not torch.equal(x50, st.cyl_c)                                       # they did move
    keep = {k: v.clone() for k, v in vars(st).items()}
    mask = torch.arange(32) % 3 == 0
    e.reset_mask(mask)
    for k, v in vars(e.course.state).items():
        assert torch.equal(v[~mask], keep[k][~mask]), k                         # others bit-identical
    # reset envs are back at time 0: positions c + a sin(phase)
    s2 = e.course.state
    x0 = s2.cyl_c + s2.cyl_mv[..., :2] * torch.sin(s2.cyl_mv[..., 3])[..., None]
    assert torch.allclose(s2.cyl_xy[mask], x0[mask], atol=1e-6)
    # the critic sees the velocities, the actor does not
    obs, priv = e.observe()
    assert priv.shape[1] == e.priv_dim and obs.shape[1] == e.obs_dim
    assert priv[:, -18:].abs().max() > 0.05


def test_critic_graft_keeps_outputs():
    from dronerl.ppo import ActorCritic, graft_wider_inputs
    torch.manual_seed(0)
    old = ActorCritic(149, 155, raw_from=80, obst_enc="pool")
    for p in old.parameters():
        p.data.normal_(0, 0.1)
    old.priv_norm.mean.normal_()
    new = ActorCritic(149, 173, raw_from=80, obst_enc="pool")
    sd = {k: v.clone() for k, v in old.state_dict().items()}
    done = graft_wider_inputs(sd, new.state_dict())
    assert set(done) == {"critic.0.weight", "priv_norm.mean", "priv_norm.var"}
    new.load_state_dict(sd)
    obs, priv = torch.randn(64, 149), torch.randn(64, 155)
    extra = torch.randn(64, 18)
    assert torch.equal(new.act_mean(obs), old.act_mean(obs))
    assert torch.allclose(new.value(torch.cat((priv, extra), 1)), old.value(priv), atol=1e-6)


def test_old_share_mixes_the_original_sampler():
    for ms in (0.0, 1.0):
        t = Track(600, "cpu", TrackCfg(**CFG, old_share=0.4, move_share=ms, gap_share=0.15), seed=12)
        t.reset(torch.ones(600, dtype=torch.bool), torch.ones(600))
        old = t.gen_stats["info"]["density"] == -1
        assert abs(old.float().mean().item() - 0.4) < 0.07
        ok, _ = validate(t.state, t.cfg)
        assert ok.all()
        assert isinstance(t.state, MovingTrackState) == (ms > 0)
        per_leg = torch.cat((t.state.cyl_on, t.state.box_on), 1).sum(1).float() / (t.state.n_gates - 1)
        assert per_leg[old].mean() > 4.0                        # the original sampler fills dense slots at difficulty 1


def test_static_layouts_into_a_moving_state_do_not_move():
    t = Track(64, "cpu", TrackCfg(**CFG, move_share=1.0), seed=4)
    t.reset(torch.ones(64, dtype=torch.bool), torch.ones(64))
    assert (t.state.cyl_mv[..., :2].norm(dim=-1) > 0).any()
    t.cfg.move_share = 0.0
    mask = torch.arange(64) % 2 == 0
    t.reset(mask, torch.ones(64))
    assert isinstance(t.state, MovingTrackState)
    assert (t.state.cyl_mv[mask] == 0).all() and (t.state.box_mv[mask] == 0).all()
    assert torch.equal(t.state.cyl_c[mask], t.state.cyl_xy[mask])
    t.advance(torch.full((64,), 7.0))
    assert torch.equal(t.state.cyl_c[mask], t.state.cyl_xy[mask])
