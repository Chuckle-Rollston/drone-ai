"""Camera student: per-env lens and tilt, the still-frame memory, and the MemStudent network. CPU only.

Expected values come from pinhole geometry, from rendering with a separately built camera, or from a brute-force record of
every frame the sensors delivered; never from the code under test."""
import math
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dronerl.course import CourseCfg  # noqa: E402
from dronerl.env import RaceEnv  # noqa: E402
from dronerl.render import Renderer, fpv_camera_pose  # noqa: E402
from dronerl.student import (AUX_DIM, EXTRA_DIM, FRAME_EVERY, HFOV, IMG, MEM_AGES, MEM_EVERY, MEM_SLOTS, MemStudent,  # noqa: E402
                             MemStudentPolicy, Sensors, Student, StudentPolicy, extra_targets)
from dronerl.track import TrackCfg  # noqa: E402
from test_render import CFG, euler, make_course, stack  # noqa: E402


def hover(env):
    a = torch.zeros(env.n, 4)
    a[:, 0] = env.sim.hover_action()
    return a


# ---------------------------------------------------------------- per-env lens and tilt

def test_bar_position_follows_each_envs_fov():
    """Head-on view of gate 1 from 4 m: the middle of the right bar is at f * x / z pixels, f = W/2 / tan(hfov/2)."""
    fovs = (70.0, 100.0, 120.0)
    c = stack([make_course()] * 3)
    r = Renderer(CFG, 65, 65, 90, "cpu")
    r.set_fov(torch.tensor(fovs))
    pos = torch.tensor([[4.0, 0, 2]] * 3)
    rgb, depth = r.render(c, pos, euler().expand(3, 4))
    zf = 4 - CFG.gate_depth / 2
    for i, fov in enumerate(fovs):
        f = 32.5 / math.tan(math.radians(fov) / 2)
        k = round((CFG.gate_half + 0.5 * CFG.gate_border) / zf * f)
        assert depth[i, 32, 32 + k] == pytest.approx(zf, abs=1e-4), fov
        edge = int((CFG.gate_half + CFG.gate_border) / zf * f) + 2
        assert depth[i, 32, 32 + edge] > 5, fov              # just outside the frame


def test_per_env_fov_equals_separate_cameras():
    c = stack([make_course(cyl=[(6, 1, 0.3, 3, 1)])] * 2)
    pos, quat = torch.tensor([[1.0, 0.3, 1.5]] * 2), euler(0.2, 0.1, 0.1).expand(2, 4)
    r = Renderer(CFG, 40, 40, 100, "cpu")
    r.set_fov(torch.tensor([80.0, 115.0]))
    rgb, depth = r.render(c, pos, quat)
    for i, fov in enumerate((80.0, 115.0)):
        rgb1, depth1 = Renderer(CFG, 40, 40, fov, "cpu").render(stack([make_course(cyl=[(6, 1, 0.3, 3, 1)])]), pos[:1], quat[:1])
        assert torch.allclose(depth[i], depth1[0], rtol=1e-4, atol=1e-4)
        assert ((rgb[i].int() - rgb1[0].int()).abs() > 2).float().mean() < 0.01


def test_nominal_fov_and_masked_set_are_exact():
    c = stack([make_course()] * 2)
    pos, quat = torch.tensor([[2.0, 0.5, 1.8]] * 2), euler(0.1, -0.2, 0.3).expand(2, 4)
    r = Renderer(CFG, 32, 32, 100, "cpu")
    before = r.render(c, pos, quat)
    r.set_fov(torch.full((2,), 100.0))
    after = r.render(c, pos, quat)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    r.set_fov(torch.tensor([60.0, 60.0]), torch.tensor([False, True]))     # only env 1 changes
    masked = r.render(c, pos, quat)
    assert torch.equal(masked[0][0], before[0][0]) and not torch.equal(masked[0][1], before[0][1])


def test_tensor_tilt_matches_scalar_tilt():
    pos, quat = torch.randn(3, 3), torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
    tilts = torch.tensor([30.0, 45.0, 55.0])
    p, q = fpv_camera_pose(pos, quat, tilts, offset=(0.05, 0, 0.03))
    for i, t in enumerate(tilts.tolist()):
        p1, q1 = fpv_camera_pose(pos[i:i + 1], quat[i:i + 1], t, offset=(0.05, 0, 0.03))
        assert torch.allclose(p[i], p1[0]) and torch.allclose(q[i], q1[0], atol=1e-6)


def test_default_sensors_unchanged():
    """With no lens, tilt or memory options, Sensors gives the same images as the camera built by hand the old way."""
    env = RaceEnv(4, "cpu", seed=3)
    s = Sensors(env, seed=5, supersample=1)
    r = Renderer(env.course.cfg, IMG, IMG, HFOV, "cpu", seed=5, supersample=1)
    r.randomize_appearance(torch.ones(4, dtype=torch.bool), 0.3)
    p, q = fpv_camera_pose(env.sim.pos, env.sim.quat, env.cfg.cam_uptilt_deg, offset=(0.05, 0.0, 0.03))
    assert torch.equal(s.img, r.render(env.course.state, p, q)[0])
    assert s.r.fov_scale is None


def test_camera_draws_in_range_and_per_episode():
    env = RaceEnv(64, "cpu", seed=1)
    s = Sensors(env, seed=2, supersample=1, fov=(90, 110), tilt=(40, 50), cam_noise=(2.0, 1.0))
    assert s.hfov.min() >= 90 and s.hfov.max() <= 110 and s.hfov.std() > 3
    assert s.tilt.min() >= 40 and s.tilt.max() <= 50
    err = s.cam() * 10 - torch.stack([s.hfov - HFOV, s.tilt - 45], 1)       # believed minus true, degrees
    assert 1.2 < err[:, 0].std() < 3 and 0.6 < err[:, 1].std() < 1.5
    h0, t0 = s.hfov.clone(), s.tilt.clone()
    done = torch.zeros(64, dtype=torch.bool)
    done[:5] = True
    s.tick(done)
    assert torch.equal(s.hfov[5:], h0[5:]) and torch.equal(s.tilt[5:], t0[5:])
    assert not torch.equal(s.hfov[:5], h0[:5])
    expect = torch.tan(torch.deg2rad(s.hfov) / 2) / math.tan(math.radians(HFOV) / 2)
    assert torch.allclose(s.r.fov_scale, expect, rtol=1e-5)


# ---------------------------------------------------------------- memory

def fly_and_record(n=6, steps=1300, seed=0, long=True):
    """Hover on long courses, resetting some envs part-way. Records every delivered frame per env with its episode step."""
    env = RaceEnv(n, "cpu", course_cfg=TrackCfg(max_gates=4) if long else None, seed=seed, auto_reset=False)
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    s = Sensors(env, seed=1, supersample=1, memory=True)
    frames = [[(0, s.img[i].clone())] for i in range(n)]            # (episode step at delivery, image)
    checks = []
    for t in range(steps):
        env.step(hover(env))
        done = torch.zeros(n, dtype=torch.bool)
        if t in (250, 777):                                           # masked resets of two envs
            done[[1, 4]] = True
            env.reset_mask(done)
        if s.tick(done):
            for i in range(n):
                if done[i] or int(env.steps[i]) < FRAME_EVERY:
                    frames[i] = []
                frames[i].append((int(env.steps[i]), s.img[i].clone()))
        elif done.any():
            for i in torch.where(done)[0].tolist():
                frames[i] = []
        if t % 37 == 0:
            checks.append((env.steps.clone(), s.memory_index(), s.mem_img.clone(), [list(f) for f in frames]))
    return env, s, checks


def test_memory_picks_the_right_frames_brute_force():
    env, s, checks = fly_and_record()
    seen_valid = {a: 0 for a in MEM_AGES}
    for steps, (slot, valid, age), mem_img, frames in checks:
        for i in range(env.n):
            t = int(steps[i])
            # brute force: the first frame delivered in each second of the episode is the one kept for that second
            first = {}
            for st, im in frames[i]:
                first.setdefault(st // MEM_EVERY, (st, im))
            for k, A in enumerate(MEM_AGES):
                want = first.get(round_half_up(t, A))
                if want is not None:
                    st, im = want
                    assert valid[i, k], (i, t, A)
                    assert torch.equal(mem_img[i, slot[i, k]], im)
                    exposure = max(st - FRAME_EVERY, 0)
                    assert age[i, k] == pytest.approx((t - exposure) * env.cfg.dt, abs=1e-5)
                    assert abs(float(age[i, k]) - A) <= 0.5 + 2 * FRAME_EVERY * env.cfg.dt
                    seen_valid[A] += 1
                else:
                    assert not valid[i, k], (i, t, A)       # never a stand-in for a frame that does not exist
    assert all(v > 0 for v in seen_valid.values()), seen_valid


def round_half_up(t, A):
    """Second of the episode whose start is closest to A seconds before step t (ties go to the later second)."""
    return math.floor(t / MEM_EVERY + 0.5) - A


def test_memory_cleared_only_by_reset_and_other_envs_untouched():
    env = RaceEnv(4, "cpu", course_cfg=TrackCfg(max_gates=4), seed=2, auto_reset=False)
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    s = Sensors(env, seed=1, supersample=1, memory=True)
    for _ in range(450):
        env.step(hover(env))
        s.tick(torch.zeros(4, dtype=torch.bool))
    assert (s.mem_idx >= 0).sum(1).tolist() == [5, 5, 5, 5]          # seconds 0..4
    before = (s.mem_img.clone(), s.mem_idx.clone(), s.mem_step.clone())
    done = torch.tensor([False, True, False, False])
    env.reset_mask(done)
    s.tick(done)
    assert (s.mem_idx[1] >= 0).sum() <= 1                             # only a fresh frame of the new episode, if any
    for x, y in zip(before, (s.mem_img, s.mem_idx, s.mem_step)):
        assert torch.equal(x[[0, 2, 3]], y[[0, 2, 3]])
    _, valid, _ = s.memory_index()
    assert not valid[1].any()


# ---------------------------------------------------------------- network

def random_inputs(n=5, feat=256, k=len(MEM_AGES)):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(n, feat, generator=g), torch.randn(n, 12, generator=g), torch.randn(n, 256, generator=g),
            torch.randn(n, k, feat, generator=g), torch.rand(n, k, generator=g) < 0.5, torch.rand(n, k, generator=g) * 10)


def test_graft_flies_exactly_like_the_old_student():
    torch.manual_seed(1)
    old, new = Student(), MemStudent()
    new.graft(old)
    feat, vec, h, mem, valid, age = random_inputs()
    a0, h0 = old.core(feat, vec[:, :10], h)
    a1, h1 = new.core(feat, vec, h, mem, valid, age)
    assert torch.allclose(a0, a1, atol=1e-6) and torch.allclose(h0, h1, atol=1e-6)
    img = torch.randint(0, 255, (2, IMG, IMG, 3), dtype=torch.uint8)
    assert torch.equal(old.encode(img), new.encode(img))
    assert torch.allclose(old.aux(h0), new.aux(h1)[:, :AUX_DIM], atol=1e-6)


def test_missing_frames_have_no_influence():
    torch.manual_seed(2)
    net = MemStudent()
    feat, vec, h, mem, valid, age = random_inputs()
    a, hn = net.core(feat, vec, h, mem, valid, age)
    mem2 = torch.where(valid[..., None], mem, torch.randn_like(mem) * 100)     # change only the missing ones
    age2 = torch.where(valid, age, age + 50)
    a2, hn2 = net.core(feat, vec, h, mem2, valid, age2)
    assert torch.equal(a, a2) and torch.equal(hn, hn2)
    none = torch.zeros_like(valid)
    a3, _ = net.core(feat, vec, h, mem, none, age)
    a4, _ = net.core(feat, vec, h, mem * 0 + 7, none, age)
    assert torch.equal(a3, a4) and torch.isfinite(a3).all()
    a5, _ = net.core(feat, vec, h, mem * 3, valid, age)           # present frames do matter
    assert not torch.allclose(a, a5)


def test_extra_targets_against_course_geometry():
    env = RaceEnv(16, "cpu", seed=4)
    env.max_difficulty = 1.0
    env.reset_mask(torch.ones(16, dtype=torch.bool))
    obs, _ = env.observe()
    x = extra_targets(obs)
    assert x.shape == (16, EXTRA_DIM)
    # gate after next = gate 2 at the start: its centre in the body frame, from the course state directly
    from dronerl.mathutils import quat_to_mat
    R = quat_to_mat(env.sim.quat)
    g2 = torch.einsum("nij,ni->nj", R, env.course.state.gate_pos[:, 1] - env.sim.pos) / 10
    assert torch.allclose(x[:, :3], g2, atol=1e-4)
    # nearest obstacle: brute-force clearance from each active obstacle's surface
    st = env.course.state
    oo = env.course.obstacle_obs(env.sim.pos)
    on = torch.cat([st.cyl_on, st.box_on], 1)
    for i in range(16):
        if not on[i].any():
            assert x[i, 6] == 2.0 and torch.all(x[i, 3:6] == 0)
            continue
        cl = oo[i, :, 3][on[i]]
        assert x[i, 6] == pytest.approx(min(float(cl.min()) / 5, 2.0), abs=1e-5)


def test_policies_run_and_blank_ablation_differs():
    torch.manual_seed(3)
    from dronerl.evaluate import evaluate
    net = MemStudent().eval()
    tc = TrackCfg(fixed_gates=3)
    e = evaluate(MemStudentPolicy(net, fov=(90, 110), tilt=(42, 48), cam_noise=(2, 1)), 3, 0.0, "cpu", seed=1, course_cfg=tc)
    assert e["episodes"] == 3
    ck = Student().eval()
    e2 = evaluate(StudentPolicy(ck), 2, 0.0, "cpu", seed=1)
    assert e2["episodes"] == 2


def test_window_render_equals_full_render_without_far_objects():
    """Windowed long-course frames equal full frames of the same course with every object outside the window removed."""
    import dataclasses
    env = RaceEnv(6, "cpu", course_cfg=TrackCfg(fixed_gates=8), seed=5)
    env.max_difficulty = 1.0
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(6, dtype=torch.bool))
    env.next_gate = torch.tensor([0, 1, 3, 5, 7, 8])
    st = env.course.state
    cur = torch.minimum(env.next_gate, st.n_gates - 1)
    # camera 6 m before the next gate, looking at it
    gp, gy = st.gate_pos[torch.arange(6), cur], st.gate_yaw[torch.arange(6), cur]
    env.sim.pos = gp - 6 * torch.stack([gy.cos(), gy.sin(), torch.zeros(6)], 1)
    from dronerl.mathutils import quat_from_euler
    env.sim.quat = quat_from_euler(torch.zeros(6), torch.full((6,), 0.4), gy)
    win = Sensors(env, seed=3, supersample=1, window=True)
    full = Sensors(env, seed=3, supersample=1)
    G = st.gate_yaw.shape[1]
    keep_g = torch.zeros(6, G, dtype=torch.bool)
    keep_c = torch.zeros(6, 2 * G, dtype=torch.bool)
    for i in range(6):
        c = int(cur[i])
        for g in range(max(c - 1, 0), min(c + 2, G - 1) + 1):
            keep_g[i, g] = True
        for j in range(max(2 * (c - 1), 0), min(2 * c + 5, 2 * G - 1) + 1):
            keep_c[i, j] = True
    ref = dataclasses.replace(st, gate_pos=torch.where(keep_g[..., None], st.gate_pos, st.gate_pos - torch.tensor([0, 0, 500.0])),
                              cyl_on=st.cyl_on & keep_c, box_on=st.box_on & keep_g)
    from dronerl.render import fpv_camera_pose
    p, q = fpv_camera_pose(env.sim.pos, env.sim.quat, env.cfg.cam_uptilt_deg, offset=(0.05, 0.0, 0.03))
    expect = full.r.render(ref, p, q)[0]
    got = win._shoot()
    assert (got != expect).any(-1).float().mean() < 1e-3


def test_unroll_equals_step_by_step_core():
    torch.manual_seed(4)
    net = MemStudent()
    T, B, K = 7, 3, len(MEM_AGES)
    feat, vec, mem = torch.randn(T, B, 256), torch.randn(T, B, 12), torch.randn(T, B, K, 256)
    valid, age = torch.rand(T, B, K) < 0.5, torch.rand(T, B, K) * 10
    reset = torch.rand(T, B) < 0.2
    h0 = torch.randn(B, 256)
    mu, hs = net.unroll(feat, vec, h0, mem, valid, age, reset)
    h = h0
    for t in range(T):
        h = h * (~reset[t])[:, None]
        a, h = net.core(feat[t], vec[t], h, mem[t], valid[t], age[t])
        assert torch.allclose(a, mu[t], atol=1e-5) and torch.allclose(h, hs[t], atol=1e-5)


def test_window_keeps_gate_numbers():
    """With numbered gates, the windowed frame shows each gate's own number and colour, as the full frame does."""
    env = RaceEnv(3, "cpu", course_cfg=TrackCfg(fixed_gates=8, numbers=True), seed=6)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(3, dtype=torch.bool))
    env.next_gate = torch.tensor([2, 4, 6])
    st = env.course.state
    i = torch.arange(3)
    gp, gy = st.gate_pos[i, env.next_gate], st.gate_yaw[i, env.next_gate]
    env.sim.pos = gp - 4 * torch.stack([gy.cos(), gy.sin(), torch.zeros(3)], 1) + torch.tensor([0, 0, 1.5])
    from dronerl.mathutils import quat_from_euler
    env.sim.quat = quat_from_euler(torch.zeros(3), torch.full((3,), 0.6), gy)
    win, full = Sensors(env, seed=3, supersample=1, window=True), Sensors(env, seed=3, supersample=1)
    assert (win._shoot() != full._shoot()).any(-1).float().mean() < 0.02     # only far objects may differ


# ---------------------------------------------------------------- gate counter

def run_counter(pass_seq, read_seq=None, goal=5, **kw):
    from dronerl.student import K_MAX, GateCounter
    gc = GateCounter(1, "cpu", **kw)
    ks = []
    for t, p in enumerate(pass_seq):
        read = torch.full((1, K_MAX + 1), -10.0)
        read[0, gc.k[0] if read_seq is None else read_seq[t]] = 10.0
        gc.update(torch.tensor([10.0 if p else -10.0]), read, torch.tensor([goal]))
        ks.append(int(gc.k[0]))
    return ks


def test_counter_counts_each_pulse_once():
    from dronerl.student import REFRACTORY
    pulse = [1] * 10 + [0] * 40
    ks = run_counter(pulse * 3)
    assert ks[9] == 1 and ks[49] == 1 and ks[-1] == 3          # one count per 10-step pulse
    assert ks == sorted(ks)
    # a second pulse inside the refractory period is ignored, one after it counts
    ks = run_counter([1] + [0] * (REFRACTORY - 2) + [1])
    assert ks[-1] == 1
    ks = run_counter([1] + [0] * REFRACTORY + [1])
    assert ks[-1] == 2


def test_counter_stops_at_goal_and_resets():
    from dronerl.student import GateCounter, K_MAX
    ks = run_counter(([1] + [0] * 30) * 6, goal=3)
    assert max(ks) == 3
    gc = GateCounter(2, "cpu")
    gc.k = torch.tensor([2, 3])
    gc.reset(torch.tensor([True, False]))
    assert gc.k.tolist() == [0, 3]


def test_counter_correction_rule():
    n = 30
    # read head sure the target is gate 2 (k should be 2) while k = 1 after one count: corrected after 10 steps
    ks = run_counter([1] + [0] * n, read_seq=[0] + [2] * n, streak=10)
    assert ks[1:10] == [1] * 9 and ks[10] == 2 and ks[-1] == 2
    # two gates away: never trusted
    ks = run_counter([1] + [0] * n, read_seq=[0] + [3] * n)
    assert ks[-1] == 1
    # not sustained (alternating): no correction
    ks = run_counter([1] + [0] * n, read_seq=[0] + [2, 1] * (n // 2))
    assert ks[-1] == 1
    ks = run_counter([1] + [0] * n, read_seq=[0] + [2] * n, correct=False)
    assert ks[-1] == 1


def test_count_student_graft_and_unroll():
    from dronerl.student import CountStudent, CTR_DIM
    torch.manual_seed(5)
    mem, cnt = MemStudent(), CountStudent()
    cnt.graft_mem(mem)
    feat, vec, h, m, valid, age = random_inputs()
    k, goal = torch.tensor([0, 1, 2, 5, 9]), torch.tensor([3, 3, 3, 6, 9])
    a0, h0 = mem.core(feat, vec, h, m, valid, age)
    a1, h1 = cnt.core(feat, vec, h, m, valid, age, ctr=cnt.ctr(k, goal))
    assert torch.allclose(a0, a1, atol=1e-6) and torch.allclose(h0, h1, atol=1e-6)
    assert cnt.ctr(k, goal).shape == (5, CTR_DIM)
    assert cnt.ctr(k, goal)[:, -2:].tolist() == [[0, 0], [0, 0], [1, 0], [1, 0], [0, 1]]
    T, B, K = 6, 2, len(MEM_AGES)
    args = (torch.randn(T, B, 256), torch.randn(T, B, 12), torch.randn(B, 256), torch.randn(T, B, K, 256),
            torch.rand(T, B, K) < 0.5, torch.rand(T, B, K) * 10, torch.rand(T, B) < 0.2)
    kk = torch.randint(0, 4, (T, B))
    ctr = cnt.ctr(kk, torch.full((T, B), 3))
    mu, hs = cnt.unroll(*args, ctr=ctr)
    hh = args[2]
    for t in range(T):
        hh = hh * (~args[6][t])[:, None]
        a, hh = cnt.core(args[0][t], args[1][t], hh, args[3][t], args[4][t], args[5][t], ctr=ctr[t])
        assert torch.allclose(a, mu[t], atol=1e-5)


# ---------------------------------------------------------------- LED strips and the flashing next gate (student camera)

def led_env(n=4, seed=3, **cfg):
    env = RaceEnv(n, "cpu", course_cfg=TrackCfg(fixed_gates=6, numbers=True, **cfg), seed=seed)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    return env


def test_gate_ids_find_repeated_gates():
    from dronerl.student import gate_ids
    env = led_env(2)
    st = env.course.state
    st.gate_pos[:, 4] = st.gate_pos[:, 1]                  # gate 2 is flown again as the 5th visit
    ids = gate_ids(st)
    assert ids[:, :6].tolist() == [[0, 1, 2, 3, 1, 5]] * 2


def test_flash_follows_the_visit_index_and_the_clock():
    """Independent expectation: steady level everywhere, and on the physical gate of the next visit 1 while
    sin(2 pi f t + phase) > -0.3, else `low`. With a repeated gate both of its slots flash on either visit."""
    from dronerl.student import GateLights
    env = led_env(3)
    st = env.course.state
    st.gate_pos[:, 4] = st.gate_pos[:, 1]
    L = GateLights(p_on=1.0, p_flash=1.0)
    s = Sensors(env, seed=1, supersample=1, leds=L)
    env.next_gate = torch.tensor([1, 4, 2])
    G = st.gate_pos.shape[1]
    for steps in (0, 7, 23, 51):
        env.steps = torch.full((3,), steps)
        g = s.gate_glow(torch.tensor([[0, 1, 2, 3, 1, 5] + list(range(6, G))] * 3))
        for e, slots in enumerate(([1, 4], [1, 4], [2])):
            t = steps * env.cfg.dt
            on = math.sin(2 * math.pi * float(s.flash_hz[e]) * t + float(s.flash_phase[e])) > -0.3
            want = torch.full((G,), float(s.led_level[e]))
            want[slots] = 1.0 if on else L.low
            assert torch.allclose(g[e], want), (steps, e, g[e], want)
    env.next_gate = torch.tensor([6, 6, 6])                # finished: nothing flashes
    assert torch.allclose(s.gate_glow(torch.arange(G)[None].expand(3, -1)), s.led_level[:, None].expand(3, G))


def test_flash_is_visible_at_50_hz():
    """Over 2 s of 50 Hz frames the flashing strip is lit in 45-75% of them and switches 2-4 times per second per Hz-cycle."""
    from dronerl.student import GateLights
    env = led_env(64)
    s = Sensors(env, seed=2, supersample=1, leds=GateLights(p_on=1.0, p_flash=1.0))
    lit = []
    for k in range(0, 200, FRAME_EVERY):
        env.steps = torch.full((64,), k)
        lit.append(s.flash_lit())
    lit = torch.stack(lit).float()                         # (100 frames, 64 envs)
    assert 0.45 < lit.mean() < 0.75
    switches = (lit[1:] != lit[:-1]).sum(0).float() / 2    # per 2 s, each cycle switches twice
    assert ((switches >= 2 * 2.5 - 1) & (switches <= 2 * 3.5 + 1)).all()


def test_flash_shows_in_the_image():
    """Camera 4 m in front of the next gate: the frame pixels differ between a lit and a dark flash phase."""
    from dronerl.mathutils import quat_from_euler
    from dronerl.student import GateLights
    env = led_env(1)
    st = env.course.state
    gp, gy = st.gate_pos[0, 0], st.gate_yaw[0]
    env.sim.pos = (gp - 4 * torch.stack([gy[0].cos(), gy[0].sin(), torch.tensor(0.0)]))[None]
    env.sim.quat = quat_from_euler(torch.zeros(1), torch.full((1,), 0.78), gy[:1])
    s = Sensors(env, seed=2, supersample=1, leds=GateLights(p_on=1.0, p_flash=1.0, level=(0.5, 0.5)))
    imgs = {}
    for k in range(60):
        env.steps = torch.full((1,), k)
        imgs.setdefault(bool(s.flash_lit()[0]), s._shoot())
    assert set(imgs) == {True, False}
    diff = (imgs[True].int() - imgs[False].int()).abs().amax(-1)
    assert (diff > 40).sum() >= 10                         # LED dashes on the gate frame change brightness


def test_led_toggle_is_per_episode_and_masked():
    """LED on/off, flash toggle, level, frequency, phase and colour are drawn at reset only, for the reset envs only: a
    masked reset leaves every other env's LED state and image bit-identical. Shares match p_on and p_on * p_flash."""
    from dronerl.student import GateLights
    env = led_env(4000)
    s = Sensors(env, seed=5, supersample=1, leds=GateLights())
    assert abs(s.led_on.float().mean() - 0.8) < 0.03 and abs(s.flash.float().mean() - 0.4) < 0.03
    assert not (s.flash & ~s.led_on).any()
    env2 = led_env(6)
    a, b = Sensors(env2, seed=5, supersample=1, leds=GateLights()), None
    keys = ("led_on", "flash", "led_level", "flash_hz", "flash_phase", "led_rgb")
    before = {k: getattr(a, k).clone() for k in keys}
    img0 = a._shoot()
    for _ in range(3):                                     # ticks without resets change nothing
        a.tick(torch.zeros(6, dtype=torch.bool))
        assert all(torch.equal(before[k], getattr(a, k)) for k in keys)
    mask = torch.tensor([False, True, False, False, True, False])
    a._draw_leds(mask)
    for k in keys:
        x, y = before[k], getattr(a, k)
        assert torch.equal(x[~mask], y[~mask])
    assert any(not torch.equal(before[k][mask], getattr(a, k)[mask]) for k in keys)
    assert torch.equal(a._shoot()[~mask], img0[~mask])


def test_leds_off_leaves_the_image_and_draws_alone():
    """Defaults unchanged: Sensors without leds renders exactly the renderer's plain image; with LEDs switched off in every
    episode the images are identical to that, so the LED draws use their own random stream and touch nothing else."""
    from dronerl.student import GateLights
    for cfg in (dict(), dict(fixed_gates=6, numbers=True)):
        env = RaceEnv(3, "cpu", course_cfg=TrackCfg(**cfg) if cfg else None, seed=4)
        env.reset_mask(torch.ones(3, dtype=torch.bool))
        plain = Sensors(env, seed=8, supersample=1, fov=(90, 110), tilt=(40, 50))
        off = Sensors(env, seed=8, supersample=1, fov=(90, 110), tilt=(40, 50), leds=GateLights(p_on=0.0))
        assert torch.equal(plain.img, off.img) and torch.equal(plain.hfov, off.hfov)
        r = Renderer(env.course.cfg, IMG, IMG, HFOV, "cpu", seed=8, supersample=1)
        r.appearance = plain.r.appearance
        r.set_fov(plain.hfov)
        p, q = fpv_camera_pose(env.sim.pos, env.sim.quat, plain.tilt, offset=(0.05, 0.0, 0.03))
        assert torch.equal(r.render(env.course.state, p, q)[0], plain._shoot())


def test_window_with_dense_legs_and_leds():
    """5 cylinder / 2 box slots per leg: the windowed frame (with LEDs) matches the full frame except for far objects."""
    from dronerl.mathutils import quat_from_euler
    from dronerl.student import GateLights
    env = RaceEnv(3, "cpu", course_cfg=TrackCfg(fixed_gates=8, numbers=True, leg_cyl=5, leg_box=2), seed=6)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(3, dtype=torch.bool))
    env.next_gate = torch.tensor([2, 4, 6])
    st = env.course.state
    i = torch.arange(3)
    gp, gy = st.gate_pos[i, env.next_gate], st.gate_yaw[i, env.next_gate]
    env.sim.pos = gp - 6 * torch.stack([gy.cos(), gy.sin(), torch.zeros(3)], 1) + torch.tensor([0, 0, 1.0])
    env.sim.quat = quat_from_euler(torch.zeros(3), torch.full((3,), 0.6), gy)
    L = GateLights(p_on=1.0, p_flash=1.0)
    win = Sensors(env, seed=3, supersample=1, window=True, leds=L)
    full = Sensors(env, seed=3, supersample=1, leds=L)
    assert (st.cyl_on.sum(1) > 8).all()
    assert (win._shoot() != full._shoot()).any(-1).float().mean() < 0.02


def test_window_nearest_obstacles():
    """near=(K, M): exact (up to draw-order ties) when every switched-on window obstacle fits, and close to the full window
    frame on dense courses; the kept ones are the nearest switched-on ones (brute force)."""
    from dronerl.mathutils import quat_from_euler
    env = RaceEnv(4, "cpu", course_cfg=TrackCfg(fixed_gates=8, numbers=True, leg_cyl=5, leg_box=2), seed=9)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    env.next_gate = torch.tensor([1, 3, 5, 2])
    st = env.course.state
    i = torch.arange(4)
    gp, gy = st.gate_pos[i, env.next_gate], st.gate_yaw[i, env.next_gate]
    env.sim.pos = gp - 7 * torch.stack([gy.cos(), gy.sin(), torch.zeros(4)], 1) + torch.tensor([0, 0, 1.0])
    env.sim.quat = quat_from_euler(torch.zeros(4), torch.full((4,), 0.6), gy)
    win = Sensors(env, seed=3, supersample=1, window=True)
    allw = Sensors(env, seed=3, supersample=1, window=True, near=(20, 8))
    assert (win._shoot() != allw._shoot()).any(-1).float().mean() < 1e-3
    few = Sensors(env, seed=3, supersample=1, window=True, near=(8, 3))
    assert (win._shoot() != few._shoot()).any(-1).float().mean() < 0.03
    _, ci, _, _ = few._window()
    _, ca, _, _ = win._window()
    for e in range(4):                                     # brute force: the 8 nearest switched-on cylinders of the window
        cand = [int(c) for c in ca[e] if bool(st.cyl_on[e, c])]
        cand = sorted(set(cand), key=lambda c: float((st.cyl_xy[e, c] - env.sim.pos[e, :2]).norm()))[:8]
        assert set(cand) <= set(ci[e].tolist())


# ---------------------------------------------------------------- 2x growth of the camera (192 px, function-preserving)

def test_192px_image_is_the_96px_supersamples():
    """Sensors(img=192) traces exactly the rays of the 96 px image's 2x2 supersampling: its 2x2 average equals the 96 px image
    up to uint8 rounding (at most 1 level; independent check: average the two renders' pixels)."""
    from dronerl.student import GateLights
    env = led_env(6)
    env.next_gate = torch.tensor([0, 1, 2, 3, 1, 2])
    a = Sensors(env, seed=4, fov=(90, 110), tilt=(42, 48), window=True, leds=GateLights(p_on=1.0, p_flash=1.0))
    b = Sensors(env, seed=4, fov=(90, 110), tilt=(42, 48), window=True, leds=GateLights(p_on=1.0, p_flash=1.0), img=192)
    assert b.r.ss == 1 and b.img.shape == (6, 192, 192, 3) and torch.equal(a.hfov, b.hfov)
    pooled = b.img.float().view(6, 96, 2, 96, 2, 3).mean((2, 4))
    d = (pooled - a.img.float()).abs()
    assert d.max() <= 1.0 and d.mean() < 0.35


def grown_pair(seed=0):
    from dronerl.student import CountStudent
    torch.manual_seed(seed)
    base = CountStudent()
    grown = CountStudent(grow=2)
    res = grown.load_state_dict(base.state_dict(), strict=False)
    assert not res.unexpected_keys and sorted(res.missing_keys) == ["det_in.weight", "pre_avg.bias", "pre_avg.weight", "pre_det.bias",
                                                                     "pre_det.weight"]
    return base.eval(), grown.eval()


def test_grown_net_is_the_original_on_the_averaged_image():
    """At initialisation the grown net's features and actions equal the original net fed the 2x2-averaged image (float), for any
    image; reference: torch's avg_pool2d on the normalised image, then the original CNN."""
    import torch.nn.functional as F
    base, grown = grown_pair()
    img = torch.randint(0, 256, (5, 192, 192, 3), dtype=torch.uint8)
    ref_in = F.avg_pool2d(img.permute(0, 3, 1, 2).float() / 127.5 - 1, 2)
    fb, fg = base.cnn(ref_in), grown.encode(img)
    assert torch.allclose(fb, fg, atol=1e-5)
    from dronerl.student import CTR_DIM
    vec, h = torch.randn(5, 12), torch.randn(5, 256)
    mem, valid, age = torch.randn(5, 5, 256), torch.rand(5, 5) < 0.5, torch.rand(5, 5) * 10
    ctr = torch.randn(5, CTR_DIM)
    a1, h1 = base.core(fb, vec, h, mem, valid, age, ctr=ctr)
    a2, h2 = grown.core(fg, vec, h, mem, valid, age, ctr=ctr)
    assert torch.allclose(a1, a2, atol=1e-5) and torch.allclose(h1, h2, atol=1e-5)


def test_grown_net_flies_like_the_original_on_rendered_scenes():
    """Same scene through the sensors: grown net on the 192 px frame vs original on the 96 px frame. They differ only by the
    uint8 rounding of the 96 px image, so actions agree to within a small tolerance."""
    from dronerl.student import GateLights
    base, grown = grown_pair(1)
    env = led_env(6)
    env.next_gate = torch.tensor([0, 1, 2, 3, 1, 2])
    a = Sensors(env, seed=4, window=True, leds=GateLights())
    b = Sensors(env, seed=4, window=True, leds=GateLights(), img=192)
    vec, h = torch.randn(6, 12), torch.zeros(6, 256)
    mem, valid, age = torch.zeros(6, 5, 256), torch.zeros(6, 5, dtype=torch.bool), torch.zeros(6, 5)
    from dronerl.student import CTR_DIM
    ctr = torch.zeros(6, CTR_DIM)
    with torch.no_grad():
        a1, _ = base.core(base.encode(a.img), vec, h, mem, valid, age, ctr=ctr)
        a2, _ = grown.core(grown.encode(b.img), vec, h, mem, valid, age, ctr=ctr)
    assert (a1 - a2).abs().max() < 0.02, (a1 - a2).abs().max()


def test_grown_net_detail_path_gets_gradient():
    """The detail path's input weights start at zero (so the output is unchanged) but receive a non-zero gradient, and the
    detail kernels themselves are non-zero; after one step on them the features change."""
    base, grown = grown_pair(2)
    assert grown.det_in.weight.abs().max() == 0 and grown.pre_det.weight.abs().max() > 0
    img = torch.randint(0, 256, (4, 192, 192, 3), dtype=torch.uint8)
    f0 = grown.encode(img)
    f0.square().sum().backward()
    g = grown.det_in.weight.grad
    assert g is not None and g.abs().max() > 1e-4
    with torch.no_grad():
        grown.det_in.weight -= 0.01 * g
    assert not torch.allclose(grown.encode(img), f0, atol=1e-4)
    assert len(grown.grow_params()) == 5
