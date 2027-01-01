"""Fused Metal kernels (dronerl/metal.py) against the PyTorch reference code they replace, on MPS. The references are the
original PyTorch implementations (QuadSim's torch step, refpath._blocked, the eager RaceEnv code), which the other test files
check against closed-form physics and hand geometry. Skipped without MPS / torch.mps.compile_shader."""
import math
import os

import pytest
import torch

from dronerl.mathutils import quat_from_euler, quat_normalize
from dronerl.metal import available
from dronerl.physics import QuadSim, params_from

pytestmark = pytest.mark.skipif(not available(), reason="no MPS / torch.mps.compile_shader")
DEV = "mps"
STATE = ("pos", "vel", "quat", "omega", "motor", "_ctrl", "_acc", "_force", "_hist", "soc", "voltage", "wind", "_gust", "_sensor",
         "last_path", "cmd", "_delay_w")
# Rounding-level bounds for one step from the same state: absolute near zero, relative 1e-5 (~80 float32 ulps) for large values
# (motor speeds ~2000 rad/s, D-term up to ~1e4 rad/s^2, accelerations ~100 m/s^2).
# _ctrl holds the D-term (gyro_f - prev) / h: one ulp of a ~10 rad/s filtered gyro (1e-6) over h = 2 ms is already 5e-4.
ONE_STEP = dict(pos=1e-5, vel=2e-5, quat=2e-6, omega=2e-5, motor=2e-3, _ctrl=2e-3, _acc=5e-3, _force=5e-3, soc=1e-6,
                voltage=2e-5, last_path=1e-5)


def pair(n, phys=(), seed=3, randomize=1.0):
    """A fused and a reference simulator in the same random initial state."""
    p = params_from(list(phys))
    sims = [QuadSim(n, DEV, p, seed=seed) for _ in range(2)]
    sims[1].backend = "torch"
    assert sims[0].backend == "metal"
    g = torch.Generator(device=DEV).manual_seed(seed + 7)
    r = torch.rand(n, 9, device=DEV, generator=g) * 2 - 1
    lvl = torch.rand(n, device=DEV, generator=g) * randomize
    for s in sims:
        s.reset(torch.ones(n, dtype=torch.bool, device=DEV), torch.tensor([0.0, 0.0, 2.0], device=DEV) + 2 * r[:, :3],
                5 * r[:, 3:6], quat_from_euler(r[:, 6], r[:, 7], 3 * r[:, 8]), 4 * r[:, 3:6].flip(1), randomize=lvl)
    return sims


def copy_state(dst, src):
    """dst takes src's complete state (evolving state, parameters, delay weights, latency walk) and step-noise stream."""
    dst.set_state(torch.ones(src.num_envs, dtype=torch.bool, device=DEV), src.get_state(), src.get_params())
    dst.cmd, dst.last_path = src.cmd, src.last_path
    if src._lat_dyn:
        dst._lat, dst._applied, dst._lat_now = src._lat, src._applied, src._lat_now
    dst._gen_step.set_state(src._gen_step.get_state())
    dst._gen_lat.set_state(src._gen_lat.get_state())


def err(a, b, k):
    return (getattr(a, k) - getattr(b, k)).abs().max().item()


@pytest.mark.parametrize("phys", [(), ("latency_walk=0.004", "latency_jitter=0.002"), ("tw_range=3,10", "ground_effect=0")])
def test_one_step_matches_reference_from_the_same_state(phys):
    """Many random states (aggressive random actions, resets with full randomisation, wind, gusts, latency walk): from the same
    state one fused step lands within float32 rounding of the reference step, and the noise/delay parts are identical."""
    fused, ref = pair(2048, phys)
    g = torch.Generator(device=DEV).manual_seed(11)
    worst = dict.fromkeys(ONE_STEP, 0.0)
    for i in range(120):
        a = torch.rand(2048, 4, device=DEV, generator=g) * 2.6 - 1.3      # beyond [-1,1]: the clamp is part of the step
        if i % 40 == 39:                                                    # masked resets now and then
            m = torch.rand(2048, device=DEV, generator=g) < 0.3
            for s in (fused, ref):
                s.reset(m, torch.zeros(2048, 3, device=DEV) + 1.5, torch.ones(2048, 3, device=DEV), quat_normalize(
                    torch.ones(2048, 4, device=DEV)), randomize=1.0)
        copy_state(fused, ref)
        fused.step(a)
        ref.step(a)
        for k in ONE_STEP:      # relative where values are large (D-term, motor speeds), absolute near zero
            x, y = getattr(fused, k), getattr(ref, k)
            worst[k] = max(worst[k], ((x - y).abs() / (1 + 1e-5 / ONE_STEP[k] * y.abs())).max().item())
        for k in ("_hist", "cmd", "_delay_w", "_sensor", "wind", "_gust"):   # torch-side or pure noise: bit-identical
            assert torch.equal(getattr(fused, k), getattr(ref, k)), k
    for k, tol in ONE_STEP.items():
        assert worst[k] <= tol, (k, worst[k])


def test_long_flight_stays_as_close_as_mps_is_to_cpu():
    """200 free-running steps (no resync): the fused/reference gap stays at rounding level, no larger than the gap between the
    reference on MPS and the reference on CPU (two correct float32 implementations)."""
    phys = ("latency_walk=0.004", "latency_jitter=0.002")
    fused, ref = pair(512, phys, randomize=0.0)      # nominal: identical noise-free streams on CPU and MPS
    cpu = QuadSim(512, "cpu", params_from(list(phys)), seed=3)
    cpu.set_state(torch.ones(512, dtype=torch.bool), ref.get_state().cpu(), ref.get_params().cpu())
    cpu.last_path = ref.last_path.cpu()
    g = torch.Generator().manual_seed(5)
    for _ in range(200):
        a = torch.rand(512, 4, generator=g) * 1.6 - 0.8
        fused.step(a.to(DEV)), ref.step(a.to(DEV)), cpu.step(a)
    for k in ("pos", "vel", "quat", "omega"):
        d_fused = err(fused, ref, k)
        d_cpu = (getattr(ref, k).cpu() - getattr(cpu, k)).abs().max().item()
        assert d_fused <= max(2 * d_cpu, 1e-5), (k, d_fused, d_cpu)
    assert torch.isfinite(fused.pos).all()


def test_masked_reset_and_snapshots():
    """Fused backend: a masked reset leaves the other envs' futures bit-identical, and state tensors taken before step() are
    never modified (the step returns new tensors)."""
    n = 64
    a, b = pair(n, ("latency_walk=0.004",))[0], pair(n, ("latency_walk=0.004",))[0]
    g = torch.Generator(device=DEV).manual_seed(2)
    for _ in range(10):
        u = torch.rand(n, 4, device=DEV, generator=g) * 2 - 1
        a.step(u), b.step(u)
    mask = torch.arange(n, device=DEV) % 3 == 0
    a.reset(mask, torch.zeros(n, 3, device=DEV), torch.ones(n, 3, device=DEV), quat_normalize(torch.ones(n, 4, device=DEV)), randomize=1.0)
    snap = {k: getattr(a, k) for k in STATE}
    copies = {k: v.clone() for k, v in snap.items()}
    for _ in range(15):
        u = torch.rand(n, 4, device=DEV, generator=g) * 2 - 1
        a.step(u), b.step(u)
    for k in STATE:
        assert torch.equal(snap[k], copies[k]), k                       # replaced, not modified in place
        if k not in ("cmd", "_delay_w"):
            assert torch.equal(getattr(a, k)[~mask], getattr(b, k)[~mask]), k


def test_hover_is_an_equilibrium():
    """Closed form on the fused path: a nominal quad at the hover action, no wind or noise, stays put (as the reference)."""
    calm = ["wind_max=0", "gust_std=0,0,0", "gyro_noise=0", "accel_noise=0", "gyro_bias=0", "accel_bias=0", "gyro_bias_rw=0",
            "accel_bias_rw=0", "battery_c=1e15", "battery_r=0", "latency=0", "ground_effect=0"]
    sim = QuadSim(8, DEV, params_from(calm))
    sim.reset(torch.ones(8, dtype=torch.bool, device=DEV), torch.tensor([[0.0, 0.0, 50.0]], device=DEV).expand(8, 3),
              torch.zeros(8, 3, device=DEV), torch.tensor([[1.0, 0, 0, 0]], device=DEV).expand(8, 4))
    a = torch.zeros(8, 4, device=DEV)
    a[:, 0] = sim.hover_action()
    for _ in range(100):
        sim.step(a)
    assert sim.vel.abs().max() < 1e-3 and (sim.pos[:, 2] - 50).abs().max() < 1e-3


def test_env_var_forces_the_reference(monkeypatch):
    monkeypatch.setenv("DRONERL_FUSED", "0")
    assert QuadSim(4, DEV).backend == "torch"
    monkeypatch.delenv("DRONERL_FUSED")
    assert QuadSim(4, DEV).backend == "metal" and QuadSim(4, "cpu").backend == "torch"
    assert QuadSim(4, DEV, dtype=torch.float32).backend == "metal"


# ------------------------------------------------------------------ refpath visibility kernel
def test_blocked_kernel_equals_reference():
    from dronerl.refpath import _blocked, _blocked_metal, _poly_box, _poly_disc
    g = torch.Generator(device=DEV).manual_seed(0)
    B, M, O, V = 37, 50, 7, 16
    X = torch.rand(B, M, 2, device=DEV, generator=g) * 20
    c = torch.rand(B, O, 2, device=DEV, generator=g) * 20
    poly = torch.cat((_poly_disc(c[:, :4], 0.3 + torch.rand(B, 4, device=DEV, generator=g), V),
                      _poly_box(c[:, 4:], 0.2 + torch.rand(B, 3, 2, device=DEV, generator=g), torch.rand(B, 3, device=DEV, generator=g) * 6,
                                torch.full((B, 3, 1, 1, 1), 0.5, device=DEV), V)), 1)
    X[:, :8] = poly[:, 0, :8]                         # corners: segments that run along edges or touch corners
    pon = torch.rand(B, O, device=DEV, generator=g) < 0.8
    ref, got = _blocked(X, X, poly, pon), _blocked_metal(X, X, poly, pon)
    assert ref.any() and (~ref).any()
    assert torch.equal(ref, got)


def test_reference_routes_identical_with_and_without_kernel(monkeypatch):
    """refpath.reference on generator-2 courses (dense obstacles, the hard-course mix): every route, length and blocked count is
    bit-identical with the Metal visibility test and its larger chunks."""
    from dronerl import refpath
    from dronerl.track import Track, TrackCfg
    cfg = TrackCfg(gen=1, max_gates=16, leg_cyl=5, leg_box=2, gap_share=0.15, density_mix=(0.05, 0.1, 0.3, 0.55), ref_path=True,
                   ref_inflate=0.7, ref_inflate_min=0.35)
    st = Track(96, DEV, cfg, seed=4).state
    kw = dict(inflate=0.7, inflate_min=0.35)
    monkeypatch.setenv("DRONERL_FUSED", "0")
    a = refpath.reference(st, **kw)
    monkeypatch.delenv("DRONERL_FUSED")
    calls = []
    for name in ("_blocked_metal", "_relax_metal"):
        f = getattr(refpath, name)
        monkeypatch.setattr(refpath, name, lambda *x, _f=f, _n=name, **k: calls.append(_n) or _f(*x, **k))
    b = refpath.reference(st, **kw)
    assert {"_blocked_metal", "_relax_metal"} <= set(calls)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_shortest_identical_with_and_without_kernels(monkeypatch):
    """refpath.shortest on random scenes (several sources and targets, overlapping polygons, switched-off slots) and on a
    mirror-symmetric scene where equal-length routes tie: costs and paths bit-identical with the Metal relaxation."""
    from dronerl import refpath
    g = torch.Generator(device=DEV).manual_seed(5)
    B, O, V = 300, 6, 8
    c = torch.rand(B, O, 2, device=DEV, generator=g) * 16 - 8
    ang = torch.arange(V, device=DEV) * (2 * math.pi / V)
    r = 0.5 + 1.5 * torch.rand(B, O, 1, device=DEV, generator=g)
    poly = c[:, :, None] + r[..., None] * torch.stack((ang.cos(), ang.sin()), -1)
    pon = torch.rand(B, O, device=DEV, generator=g) < 0.8
    src = torch.rand(B, 3, 2, device=DEV, generator=g) * 4 - torch.tensor([12.0, 2.0], device=DEV)
    dst = torch.rand(B, 2, 2, device=DEV, generator=g) * 4 + torch.tensor([8.0, -2.0], device=DEV)
    sym = torch.tensor([[[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]], device=DEV) * 1.5   # square on the line
    cases = [(src, dst, poly, pon),
             (torch.tensor([[[-6.0, 0.0]]], device=DEV), torch.tensor([[[6.0, 0.0]]], device=DEV), sym[:, None],
              torch.ones(1, 1, dtype=torch.bool, device=DEV))]
    for case in cases:
        monkeypatch.setenv("DRONERL_FUSED", "0")
        a = refpath.shortest(*case)
        monkeypatch.setenv("DRONERL_FUSED", "1")
        b = refpath.shortest(*case)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ------------------------------------------------------------------ torch.compile of the environment (DRONERL_COMPILE=1)
@pytest.mark.skipif(os.environ.get("DRONERL_TEST_COMPILE", "1") == "0", reason="compile test disabled")
def test_compiled_env_matches_eager(monkeypatch):
    """Two identical long-track envs, one with DRONERL_COMPILE=1: the same actions give the same gates, crashes, resets and
    done flags, and observations/rewards within float32 rounding, over 150 steps with auto-resets."""
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.track import TrackCfg
    ecfg = EnvCfg(k_xt=0.05, route_obs=6, mid_start=0.2, k_near=0.5, r_gate_fast=60, priv_obst_vel=True, priv_leg_time=True,
                  pl3_shape=True, loop_shape=True, r_lap_fast=50)
    ccfg = TrackCfg(gen=1, max_gates=12, leg_cyl=5, leg_box=2, gap_share=0.15, tilt_share=0.2, pl3_share=0.3, split_share=0.3,
                    loop_share=0.03, ref_inflate=0.7, ref_inflate_min=0.35)
    phys = params_from(["latency_walk=0.004", "latency_jitter=0.002"])
    envs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_COMPILE", flag)
        e = RaceEnv(256, DEV, ecfg, ccfg, phys, seed=9)
        e.set_curriculum(1.0)
        envs.append(e)
    monkeypatch.delenv("DRONERL_COMPILE")
    g = torch.Generator(device=DEV).manual_seed(3)
    o_eager, o_comp = envs[0].observe()[0], envs[1].observe()[0]
    assert (o_eager - o_comp).abs().max() < 1e-4
    flips = 0
    for t in range(150):
        envs[1].sim.set_state(torch.ones(256, dtype=torch.bool, device=DEV), envs[0].sim.get_state())   # no chaotic drift
        a = torch.rand(256, 4, device=DEV, generator=g) * 2 - 1
        a[:, 0] = 0.3
        r0, r1 = envs[0].step(a), envs[1].step(a)
        flips += int((r0[3] != r1[3]).sum())
        assert torch.equal(r0[5]["gates"], r1[5]["gates"])
        assert torch.equal(r0[5]["reason"], r1[5]["reason"])
        ok = r0[3] == r1[3]
        assert (r0[2] - r1[2])[ok].abs().max() < 1e-3, t
        assert (r0[0] - r1[0]).abs().max() < 1e-3, t
    assert flips == 0


def test_course_sampling_identical_with_and_without_kernels(monkeypatch):
    """Generator-2 sampling of the hard-course mix (both samplers, every element, validation with routes): every layout and route
    is bit-identical with the Metal kernels (refpath visibility, metal.cdist_min) and without."""
    from dronerl.track import Track, TrackCfg
    cfg = TrackCfg(gen=1, old_share=0.45, max_gates=28, pl3_room=True, split_room=True, mloop_room=True, hp_room=True, gates_hi=12,
                   old_max_gates=15, gap_share=0.15, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, tilt_share=0.2,
                   tilt_gates=0.6, tilt_max_deg=30, loop_share=0.03, pl3_share=0.4, split_share=0.55, split_pl3=True, split_tries=8,
                   dive_share=0.3, density_mix=(0.05, 0.1, 0.3, 0.55), mloop_share=0.3, hp_share=0.22, hp_tries=6, long_share=0.35,
                   ref_path=True)
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_FUSED", flag)
        tr = Track(8, DEV, cfg, seed=21)
        tr.build_bank(torch.ones(192, device=DEV))
        out.append((tr.bank, tr.bank_ref))
    (a, ra), (b, rb) = out
    for k, v in vars(a).items():
        assert torch.equal(v, getattr(b, k)), k
    assert torch.equal(ra, rb)


def test_moving_obstacles_identical_with_and_without_row_subset(monkeypatch):
    """add_motion on the courses that have moving obstacles only (fused path) gives every layout and motion bit for bit."""
    from dronerl.track import Track, TrackCfg
    cfg = TrackCfg(gen=1, max_gates=16, leg_cyl=5, leg_box=2, density_mix=(0.05, 0.1, 0.3, 0.55), move_share=0.3, ref_path=True,
                   ref_inflate=0.7, ref_inflate_min=0.35)
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_FUSED", flag)
        tr = Track(8, DEV, cfg, seed=33)
        tr.build_bank(torch.ones(256, device=DEV))
        out.append((tr.bank, tr.bank_ref))
    (a, ra), (b, rb) = out
    assert float(a.cyl_mv[..., 2].gt(0).float().mean()) > 0.01      # some obstacles do move
    for k, v in vars(a).items():
        assert torch.equal(v, getattr(b, k)), k
    assert torch.equal(ra, rb)


def test_cdist_min_equals_cdist():
    from dronerl.metal import cdist_min
    g = torch.Generator(device=DEV).manual_seed(0)
    for B, M, K, gx, gy in ((64, 96, 216, 8, 216), (64, 96, 8, 8, 8), (8, 1568, 224, 1, 8), (7, 40, 30, 4, 3)):
        x, y = torch.rand(B, M, 2, device=DEV, generator=g) * 180 - 90, torch.rand(B, K, 2, device=DEV, generator=g) * 180 - 90
        x[:, :3] = y[:, :3]                               # zero distances (cdist clamps at 0)
        ref = torch.cdist(x, y).view(B, M // gx, gx, K // gy, gy).amin((2, 4))
        assert torch.equal(cdist_min(x, y, gx, gy), ref)


def _enc_case(B=3000, seed=0):
    """An fs3a-shaped ActorCritic with non-zero encoder output maps, and observations with random slot flags, slots that tie
    (all-zero features), samples with every slot off, and both signs of pre-activation."""
    from dronerl.ppo import ActorCritic
    torch.manual_seed(seed)
    net = ActorCritic(149, 174, raw_from=62, obst_enc=True)
    for e in (net.enc_a, net.enc_c):
        torch.nn.init.normal_(e.out.weight, std=0.05)
        torch.nn.init.normal_(e.out.bias, std=0.05)
    o = torch.randn(B, 149) * 2
    on = (torch.rand(B, 6) < 0.6).float()
    on[:50] = 0
    o[:, 125:131] = on
    o[50:100, 65:125] = 0
    p = torch.cat([o, torch.randn(B, 25)], 1)
    return net, o, p


def test_fused_encoder_pair_matches_float64_reference():
    """fastenc.pair (both pooled encoders, hand-written backward, Metal pooling kernels) against the ObstacleEncoder modules
    run with autograd in float64 on the CPU: outputs and every parameter gradient within float32 rounding."""
    from dronerl import fastenc
    net, o, _ = _enc_case()
    ga, gc = torch.randn(o.shape[0], 512), torch.randn(o.shape[0], 512)
    encs = (net.enc_a, net.enc_c)
    ref = [e.double() for e in (type(net.enc_a)(65, 512), type(net.enc_a)(65, 512))]
    for r, e in zip(ref, encs):
        r.load_state_dict({k: v.double() for k, v in e.state_dict().items()})
    ya, yc = ref[0](o.double()), ref[1](o.double())
    ((ya * ga.double()).sum() + (yc * gc.double()).sum()).backward()
    m = [e.to(DEV) for e in encs]
    fa, fc = fastenc.pair(m[0], m[1], o.to(DEV))
    ((fa * ga.to(DEV)).sum() + (fc * gc.to(DEV)).sum()).backward()
    for want, got in ((ya, fa), (yc, fc)):
        assert (got.detach().cpu().double() - want).abs().max() < 1e-5 * want.abs().max()
    for r, e in zip(ref, m):
        for (k, pr), pe in zip(r.named_parameters(), e.parameters()):
            err = (pe.grad.cpu().double() - pr.grad).abs().max() / pr.grad.abs().max()
            assert err < 1e-4, (k, err.item())


def test_fused_encoder_ties_follow_amax_rule():
    """Tied maxima share the max gradient evenly (torch.amax's rule): with every slot's features equal, each active slot gets
    the same gradient, and switched-off slots none."""
    from dronerl import fastenc
    net, o, _ = _enc_case(B=64)
    o[:, 65:125] = o[:, 65:75].repeat(1, 6)
    e = [x.to(DEV) for x in (net.enc_a, net.enc_c)]
    for mode in ("ref", "fused"):
        for x in e:
            x.zero_grad()
        ya, yc = (e[0](o.to(DEV)), e[1](o.to(DEV))) if mode == "ref" else fastenc.pair(e[0], e[1], o.to(DEV))
        (ya.sum() + yc.sum()).backward()
        g = [p.grad.clone() for x in e for p in x.parameters()]
        if mode == "ref":
            want = g
    for a, b in zip(want, g):
        assert (a - b).abs().max() <= 1e-4 * a.abs().max() + 1e-6


def test_actor_critic_fused_equals_reference(monkeypatch):
    """ActorCritic.both with the fused encoders: same outputs and same gradients (float rounding) as with DRONERL_FUSED=0."""
    net, o, p = _enc_case()
    net, o, p = net.to(DEV), o.to(DEV), p.to(DEV)
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_FUSED", flag)
        net.zero_grad(set_to_none=True)
        mu, v = net.both(o, p)
        (mu.square().sum() + v.square().sum()).backward()
        out.append((mu.detach(), v.detach(), [q.grad.clone() for q in net.parameters() if q.grad is not None]))
    (mr, vr, gr), (mf, vf, gf) = out
    assert (mr - mf).abs().max() <= 1e-5 * mr.abs().max() and (vr - vf).abs().max() <= 1e-5 * vr.abs().max()
    assert len(gr) == len(gf)
    for a, b in zip(gr, gf):
        assert (a - b).abs().max() <= 1e-4 * a.abs().max() + 1e-7


def test_masked_self_min_equals_cdist():
    from dronerl.metal import masked_self_min
    g = torch.Generator(device=DEV).manual_seed(1)
    for D, K in ((3, 280), (2, 40), (3, 26)):
        x = torch.rand(50, K, D, device=DEV, generator=g) * 120 - 60
        x[:, 5] = x[:, 9]                                 # a zero distance
        a, c = torch.rand(50, K, device=DEV, generator=g) < 0.5, torch.rand(50, K, device=DEV, generator=g) < 0.5
        a[0], c[1] = False, False                         # no pair: 1e9
        dist = torch.cdist(x, x)
        ref = torch.where(a[:, :, None] & c[:, None, :], dist, torch.full_like(dist, 1e9)).amin((1, 2))
        assert torch.equal(masked_self_min(x, a, c), ref)


# ------------------------------------------------------------------ renderer (fastrender: render._trace as one Metal kernel)
def _render_case(kind, n=48, seed=0):
    """A course state and camera poses for it: cameras scattered within a few metres of the gates (in front, behind, inside the
    opening, beside), looking in random directions, plus the course config."""
    from dronerl.course import Course, CourseCfg
    from dronerl.track import Track, TrackCfg
    g = torch.Generator(device=DEV).manual_seed(seed)
    if kind == "two_gate":
        cfg = CourseCfg()
        c = Course(n, DEV, cfg, seed=seed)
        c.reset(torch.ones(n, dtype=torch.bool, device=DEV), torch.ones(n, device=DEV))
    else:
        cfg = TrackCfg(gen=1, max_gates=10, numbers=kind != "long", tilt_share=0.5 if kind == "tilt" else 0.0, tilt_gates=0.8,
                       tilt_max_deg=30.0, pl3_share=0.3 if kind == "tilt" else 0.0, pl3_room=kind == "tilt")
        c = Track(n, DEV, cfg, seed=seed)
    st = c.state
    k = torch.randint(0, 2, (n,), device=DEV, generator=g)
    centre = st.gate_pos.gather(1, k[:, None, None].expand(n, 1, 3))[:, 0]
    pos = centre + (torch.rand(n, 3, device=DEV, generator=g) * 2 - 1) * torch.tensor([5.0, 3.0, 1.0], device=DEV)
    pos[:, 2] = pos[:, 2].clamp(min=0.3)
    pos[:4] = centre[:4]                                             # inside the opening
    q = torch.randn(n, 4, device=DEV, generator=g)
    return cfg, st, pos, q / q.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize("kind", ["two_gate", "long", "numbers", "tilt"])
def test_metal_renderer_matches_pytorch(kind, monkeypatch):
    """Renderer.render through the Metal kernel against the eager PyTorch renderer, same scenes, with per-env appearance, FOV,
    numbers, LED strips and stacked-gate signs where the course has them: uint8 images equal except single pixels flipped by
    rounding on edges (the eager and compiled PyTorch paths differ from each other by as much), depth equal to rounding."""
    from dronerl.render import Renderer
    cfg, st, pos, q = _render_case(kind)
    n = pos.shape[0]
    G = st.gate_yaw.shape[1]
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_FUSED", flag)
        r = Renderer(cfg, 64, 48, 100, DEV, compile=False, seed=3, supersample=2)
        r.randomize_appearance(torch.ones(n, dtype=torch.bool, device=DEV), 0.5)
        r.set_fov(torch.linspace(85, 115, n, device=DEV))
        kw = {}
        if kind in ("numbers", "tilt"):
            kw = dict(gate_num=(torch.arange(G, device=DEV) + 1).float().expand(n, G).flip(1).contiguous(),
                      gate_glow=torch.linspace(-0.5, 1.0, n * G, device=DEV).view(n, G), led_rgb=(1.0, 0.6, 0.3))
        out.append(r.render(st, pos, q, **kw))
    (a, da), (b, db) = out
    diff = (a.int() - b.int()).abs().amax(-1)
    assert (diff > 0).float().mean() < 1e-3 and (diff > 1).float().mean() < 2e-4
    assert ((da - db).abs() > 1e-3 * da).float().mean() < 2e-4


@pytest.mark.parametrize("kind", ["two_gate", "numbers"])
def test_metal_renderer_draws_the_drone_like_pytorch(kind, monkeypatch):
    """Chase views (video.py): the drone (arms, body, nose, rotor discs) and its ground shadow through the Metal kernel against
    the eager PyTorch renderer. Cameras 0.5-1.5 m behind and above drones in random attitudes, some drones low over the ground
    so the shadow shows; the drone must cover a good share of the pixels for the test to mean anything."""
    from dronerl import fastrender
    from dronerl.mathutils import quat_rotate
    from dronerl.render import Renderer
    cfg, st, pos, q = _render_case(kind, n=32, seed=4)
    n = pos.shape[0]
    g = torch.Generator(device=DEV).manual_seed(9)
    dpos = pos.clone()
    dpos[: n // 2, 2] = 0.15 + 0.3 * torch.rand(n // 2, device=DEV, generator=g)
    yaw = 6.283 * torch.rand(n, device=DEV, generator=g)
    cam_q = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)
    pitch = torch.tensor([math.cos(0.2), 0.0, math.sin(0.2), 0.0], device=DEV)          # nose down ~23 deg
    w1, x1, y1, z1 = cam_q.unbind(1)
    w2, x2, y2, z2 = pitch
    cam_q = torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
    back = 0.5 + torch.rand(n, 1, device=DEV, generator=g)
    fwd = quat_rotate(cam_q, torch.tensor([1.0, 0.0, 0.0], device=DEV).expand(n, 3))
    cam = dpos - back * fwd
    called, orig = [], fastrender.trace
    monkeypatch.setattr(fastrender, "trace", lambda *a: called.append(1) or orig(*a))
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DRONERL_FUSED", flag)
        r = Renderer(cfg, 96, 72, 90, DEV, compile=False, seed=3, supersample=2)
        r.randomize_appearance(torch.ones(n, dtype=torch.bool, device=DEV), 0.5)
        out.append(r.render(st, cam, cam_q, drone_pos=dpos, drone_quat=q))
        without = r.render(st, cam, cam_q)[0]
    assert len(called) == 2                                          # with and without the drone, both through the kernel
    (a, da), (b, db) = out
    assert (a != without).any(-1).float().mean() > 0.03              # the drone and shadow are really in the pictures
    diff = (a.int() - b.int()).abs().amax(-1)
    assert (diff > 0).float().mean() < 1e-3 and (diff > 1).float().mean() < 2e-4
    assert ((da - db).abs() > 1e-3 * da).float().mean() < 2e-4


def test_metal_renderer_falls_back_for_marks(monkeypatch):
    """Rainbow `marks` signs are not in the kernel: render() must take the PyTorch path."""
    from dronerl import fastrender
    from dronerl.render import Renderer
    from dronerl.track import Track, TrackCfg
    cfg = TrackCfg(gen=1, max_gates=6, marks=True)
    st = Track(4, DEV, cfg, seed=1).state
    pos = st.gate_pos[:, 0] - torch.tensor([4.0, 0.0, 0.0], device=DEV)
    q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV).expand(4, 4).contiguous()
    called, orig = [], fastrender.trace
    monkeypatch.setattr(fastrender, "trace", lambda *a: called.append(1) or orig(*a))
    Renderer(cfg, 32, 24, 100, DEV, compile=False).render(st, pos, q)
    assert not called


def _unroll_case(net, T=60, B=24, seed=5):
    from dronerl.student import CTR_DIM
    g = torch.Generator().manual_seed(seed)
    K = len(net.ages)
    r = lambda *s: torch.randn(*s, generator=g)
    x = dict(feat=r(T, B, net.hp["feat"]), vec=r(T, B, net.vec[0].in_features), h=r(B, net.hp["hidden"]),
             mem=r(T, B, K, net.hp["feat"]), valid=torch.rand(T, B, K, generator=g) < 0.5,
             age=10 * torch.rand(T, B, K, generator=g), reset=torch.rand(T, B, generator=g) < 0.05, ctr=r(T, B, CTR_DIM))
    x["valid"][:, 0] = False                       # a sequence with no remembered frame at all (only the null token)
    return x, r(T, B, 4), r(T, B, net.hp["hidden"])


def _unroll_grads(net, x, dy, dh, dev, dtype):
    n = net.to(dev, dtype)
    n.zero_grad()
    a = {k: (v.to(dev, dtype) if v.dtype.is_floating_point else v.to(dev)) for k, v in x.items()}
    a["feat"].requires_grad_()
    a["h"].requires_grad_()
    mu, hs = n.unroll(a["feat"], a["vec"], a["h"], a["mem"], a["valid"], a["age"], a["reset"], ctr=a["ctr"])
    ((mu * dy.to(dev, dtype)).sum() + (hs * dh.to(dev, dtype)).sum()).backward()
    out = {"mu": mu, "hs": hs, "dfeat": a["feat"].grad, "dh0": a["h"].grad}
    out.update({"d_" + k: p.grad for k, p in n.named_parameters() if p.grad is not None})
    return {k: v.detach().cpu().double() for k, v in out.items()}


def test_metal_student_unroll_matches_float64(monkeypatch):
    """CountStudent.unroll with the Metal recurrence (dronerl/fastgru.py: attention read + GRU cell, forward and BPTT) against
    the PyTorch unroll in float64 on the CPU: outputs and every gradient (parameters, features, initial state)."""
    from dronerl.student import CountStudent
    torch.manual_seed(0)
    net = CountStudent()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x, dy, dh = _unroll_case(net)
    ref = _unroll_grads(net, x, dy, dh, "cpu", torch.float64)
    calls = []
    import dronerl.fastgru as fg
    orig = fg.run
    monkeypatch.setattr(fg, "run", lambda *a: calls.append(1) or orig(*a))
    got = _unroll_grads(net, x, dy, dh, DEV, torch.float32)
    assert calls, "the Metal recurrence was not used"
    assert set(got) == set(ref) and len(got) > 20
    for k in ref:
        scale = ref[k].abs().max().item()
        assert (got[k] - ref[k]).abs().max().item() <= 2e-5 * max(scale, 1.0), k
