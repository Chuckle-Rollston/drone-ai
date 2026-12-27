"""Safety knob (26 Dec 2026): per-episode s in [0, 1] as the last observation column, reward terms scaled per env, and the
zero-column graft that lets pre-knob checkpoints act identically at any s (CPU). Expected values are written out by hand."""
import math
import os
import subprocess
import sys

import pytest
import torch

from dronerl.env import EnvCfg, RaceEnv, safety_mult
from dronerl.ppo import ActorCritic, graft_wider_inputs
from dronerl.track import TrackCfg

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_multiplier_hand_values():
    s = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    # lo^(1-2s) below 0.5, hi^(2s-1) above: 0.5, sqrt(0.5), 1, sqrt(2), 2
    assert torch.allclose(safety_mult(s, 0.5, 2.0), torch.tensor([0.5, 0.70710678, 1.0, 1.41421356, 2.0]), atol=1e-6)
    assert torch.allclose(safety_mult(s, 2.5, 0.7), torch.tensor([2.5, 1.58113883, 1.0, 0.83666003, 0.7]), atol=1e-6)
    assert safety_mult(torch.tensor([0.5]), 0.3, 2.5).item() == 1.0                 # exactly 1: s = 0.5 is the old reward


def _cfg(**kw):
    return EnvCfg(bank_size=48, k_near=1.5, near_clear=0.6, k_rate=0.001, k_smooth=0.4, r_time=0.01, r_crash=30, **kw)


@pytest.mark.parametrize("long", [False, True])
def test_knob_off_and_neutral_knob_are_bit_identical(long):
    """safety=True at s = 0.5 changes nothing but the appended column: same simulation, observations, rewards and resets."""
    cc = TrackCfg() if long else None
    a = RaceEnv(16, "cpu", _cfg(), cc, seed=3)
    b = RaceEnv(16, "cpu", _cfg(safety=True, safety_fixed=0.5), cc, seed=3)
    for e in (a, b):
        e.set_curriculum(1.0)
    assert b.obs_dim == a.obs_dim + 1 and b.priv_dim == a.priv_dim + 1 and b.raw_from == a.raw_from
    g = torch.Generator().manual_seed(0)
    dones = 0
    for _ in range(150):
        act = torch.rand(16, 4, generator=g) * 2 - 1
        act[:, 0] = act[:, 0] * 0.5 - 0.5                                   # weak thrust: crashes (and resets) come soon
        oa, pa, ra, da, *_ = a.step(act)
        ob, pb, rb, db, *_ = b.step(act)
        assert torch.equal(ob[:, :-1], oa) and torch.equal(pb[:, :-1], pa) and torch.equal(ra, rb) and torch.equal(da, db)
        assert torch.equal(ob[:, -1], torch.full((16,), 0.5)) and torch.equal(pb[:, -1], ob[:, -1])
        dones += int(da.sum())
    assert dones > 0                                                       # resets happened on the way


def test_reward_terms_scale_with_the_knob_by_hand():
    """Two envs identical but for s (0 and 1): the reward difference per step is each scaled term times (m(0) - m(1)), with the
    multipliers of EnvCfg's defaults written out: time 2.5 / 0.7, crash 0.5 / 2, smoothness 0.7 / 2, rate 0.7 / 2, near-miss
    cost 0.3 / 2.5 at distance 0.6 * 0.5 / 0.6 * 1. The clearance is pinned at 0.2 m (the clearance itself is not under test)."""
    cfg = dict(k_view=0.0, k_smooth=0.1, k_rate=0.002, k_near=1.5, near_clear=0.6, r_time=0.01, r_crash=20, push_prob=0.0)
    envs = [RaceEnv(4, "cpu", EnvCfg(safety=True, safety_fixed=s, **cfg), seed=5, auto_reset=False) for s in (0.0, 1.0)]
    for e in envs:
        e._clearance = lambda pos, e=e: torch.full((e.n,), 0.2)
    assert torch.equal(envs[0].safety, torch.zeros(4)) and torch.equal(envs[1].safety, torch.ones(4))
    g = torch.Generator().manual_seed(1)
    hover = envs[0].sim.hover_action()
    prev = torch.stack([hover, torch.zeros(4), torch.zeros(4), torch.zeros(4)], 1)
    crashed_once = False
    live = torch.ones(4, dtype=torch.bool)
    for t in range(200):
        if t < 8:
            act = torch.cat([hover[:, None], (torch.rand(4, 3, generator=g) * 2 - 1) * 0.3], 1)
        else:
            act = torch.tensor([[-1.0, 0.0, 0.0, 0.0]]).expand(4, -1)          # motors idle: falls to the ground
        out = [e.step(act) for e in envs]
        r0, r1, done, info = out[0][2], out[1][2], out[0][3], out[0][5]
        assert torch.equal(done, out[1][3])                                 # the knob does not change the flight
        assert torch.equal(envs[0].sim.pos, envs[1].sim.pos)
        fail = (info["crashed"] | info["missed"]).float()
        w2 = envs[0].sim.omega.square().sum(1)
        da2 = (act.clamp(-1, 1) - prev).square().sum(1)
        near = lambda k, nc: k * max(0.0, nc - 0.2) / nc
        want = (-0.01 * (2.5 - 0.7) - 20 * 1.0 * fail * (0.5 - 2.0) - 0.1 * 1.0 * da2 * (0.7 - 2.0) - 0.002 * w2 * (0.7 - 2.0)
                - (near(1.5 * 0.3, 0.3) - near(1.5 * 2.5, 0.6)) * (1 - fail))
        assert torch.allclose((r0 - r1)[live], want[live], atol=2e-5), (t, r0 - r1, want)
        crashed_once |= bool((done & live).any())
        live = live & ~done
        prev = act.clamp(-1, 1)
        if not live.any():
            break
    assert crashed_once and not live.any()


def test_draws_ends_uniform_constant_and_masked():
    c = EnvCfg(safety=True)
    env = RaceEnv(20000, "cpu", c, seed=9, auto_reset=False)
    s = env.safety
    z, o = (s == 0).float().mean().item(), (s == 1).float().mean().item()
    assert abs(z - 0.1) < 0.01 and abs(o - 0.1) < 0.01                    # safety_ends 0.2: half at each end
    mid = s[(s > 0) & (s < 1)]
    assert abs(mid.mean().item() - 0.5) < 0.01 and abs(mid.var().item() - 1 / 12) < 0.003     # uniform on [0, 1]
    assert torch.equal(env.observe()[0][:, -1], s)
    for _ in range(3):                                                      # constant through the flight
        env.step(torch.zeros(20000, 4))
        assert torch.equal(env.safety, s)
    m = torch.zeros(20000, dtype=torch.bool)
    m[:100] = True
    env.reset_mask(m)
    assert torch.equal(env.safety[100:], s[100:]) and not torch.equal(env.safety[:100], s[:100])
    assert torch.allclose(env.sf_mult[:, 0], safety_mult(env.safety, 0.5, 2.0))


def test_other_random_streams_unchanged_by_the_draw():
    """Drawn knob vs no knob: same layouts, starts and physics (the knob has its own generator)."""
    a = RaceEnv(32, "cpu", EnvCfg(), seed=4)
    b = RaceEnv(32, "cpu", EnvCfg(safety=True), seed=4)
    assert torch.equal(a.sim.pos, b.sim.pos) and torch.equal(a.course.state.gate_pos, b.course.state.gate_pos)
    act = torch.rand(32, 4, generator=torch.Generator().manual_seed(2)) * 2 - 1
    oa, *_ = a.step(act)
    ob, *_ = b.step(act)
    assert torch.equal(oa, ob[:, :-1])


@pytest.mark.parametrize("enc", [False, "pool"])
def test_graft_acts_identically_at_any_knob(enc):
    """A pre-knob checkpoint grafted onto the knob-wide network (one zero input column for actor and critic, norm stats extended)
    gives bit-identical actions and values for every s."""
    a = RaceEnv(8, "cpu", _cfg(), TrackCfg(), seed=1)
    b = RaceEnv(8, "cpu", _cfg(safety=True), TrackCfg(), seed=1)
    torch.manual_seed(1)
    old = ActorCritic(a.obs_dim, a.priv_dim, raw_from=a.raw_from, obst_enc=enc)
    for m in (old.obs_norm, old.priv_norm):
        m.mean.normal_()
        m.var.uniform_(0.5, 2)
    new = ActorCritic(b.obs_dim, b.priv_dim, raw_from=b.raw_from, obst_enc=enc)
    sd = old.state_dict()
    done = graft_wider_inputs(sd, new.state_dict())
    assert {"actor.0.weight", "critic.0.weight", "obs_norm.mean", "obs_norm.var", "priv_norm.mean", "priv_norm.var"} <= set(done)
    new.load_state_dict(sd)
    x, p = torch.randn(64, a.obs_dim), torch.randn(64, a.priv_dim)
    with torch.no_grad():
        ref_a, ref_v = old.act_mean(x), old.value(p)
        for s in (0.0, 0.3, 0.5, 1.0):
            k = torch.full((64, 1), s)
            assert torch.equal(new.act_mean(torch.cat([x, k], 1)), ref_a)
            assert torch.equal(new.value(torch.cat([p, k], 1)), ref_v)


def test_train_script_grafts_a_pre_knob_checkpoint(tmp_path):
    """train.py --resume of a checkpoint without the knob, with --set safety=1: runs, and the saved net has the wider first layers."""
    base = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--envs", "32", "--iters", "2", "--device", "cpu",
            "--save-every", "2", "--eval-every", "1000", "--eval-episodes", "8"]
    subprocess.run(base + ["--name", "old", "--set", "horizon=8"], cwd=tmp_path, check=True, capture_output=True)
    old = tmp_path / "runs" / "old" / "ckpt_00002.pt"
    r = subprocess.run(base + ["--name", "knob", "--resume", str(old), "--set", "horizon=8", "safety=1", "sf_time=3,0.5"],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "zero-initialised new input columns" in r.stdout
    a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in (old, tmp_path / "runs" / "knob" / "ckpt_00002.pt"))
    assert b["net"]["actor.0.weight"].shape[1] == a["net"]["actor.0.weight"].shape[1] + 1
    assert b["env_cfg"]["safety"] is True and tuple(b["env_cfg"]["sf_time"]) == (3.0, 0.5)


def test_teacher_policy_flies_at_a_fixed_knob(tmp_path):
    from dronerl.evaluate import evaluate
    from dronerl.policies import teacher_policy
    env = RaceEnv(4, "cpu", EnvCfg(safety=True), seed=0)
    net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from)
    p = tmp_path / "k.pt"
    torch.save(dict(net=net.state_dict(), hp=net.hp, env_cfg=vars(EnvCfg(safety=True))), p)
    seen = []
    pol = teacher_policy(str(p), "cpu", safety=0.25)
    assert pol.env_overrides == dict(safety=True, safety_fixed=0.25)

    def spy(env, obs):
        seen.append(obs[:, -1].clone())
        return pol(env, obs)
    spy.env_overrides = pol.env_overrides
    evaluate(spy, 4, 1.0, "cpu", seed=1)                                    # two-gate course: allowed for the knob override
    assert all(torch.equal(x, torch.full((4,), 0.25)) for x in seen)


def test_scaled_centred_knob_column():
    """safety_obs = 3: the column is 3 (2s - 1) (s = 0 -> -3, 0.5 -> 0, 1 -> 3) in both inputs; env.safety stays s; rewards as raw."""
    for s, want in ((0.0, -3.0), (0.5, 0.0), (0.8, 1.8), (1.0, 3.0)):
        env = RaceEnv(2, "cpu", EnvCfg(safety=True, safety_fixed=s, safety_obs=3.0), seed=0)
        o, p = env.observe()
        assert torch.allclose(o[:, -1], torch.full((2,), want), atol=1e-6) and torch.equal(p[:, -1], o[:, -1])
        assert torch.equal(env.safety, torch.full((2,), s))
    from dronerl.policies import env_overrides
    assert env_overrides(dict(env_cfg=vars(EnvCfg(safety=True, safety_obs=3.0)))) == dict(safety=True, safety_obs=3.0)


def test_end_terms_by_hand():
    """sf_fast / sf_slow: s = 0 earns sf_fast * progress * min(v, 30) / 20 extra, s = 1 pays sf_slow * max(0, v - vsafe), s = 0.5 neither
    (exactly the plain reward). Progress = |gate 1 - previous position| - |gate 1 - position|, from the course geometry."""
    cfg = dict(k_view=0.0, k_smooth=0.0, k_rate=0.0, r_time=0.0, push_prob=0.0, sf_fast=0.5, sf_slow=0.02, sf_vsafe=1.0)
    envs = [RaceEnv(4, "cpu", EnvCfg(safety=True, safety_fixed=s, **cfg), seed=7, auto_reset=False) for s in (0.0, 0.5, 1.0)]
    plain = RaceEnv(4, "cpu", EnvCfg(**{k: v for k, v in cfg.items() if not k.startswith("sf_")}), seed=7, auto_reset=False)
    hover = envs[0].sim.hover_action()
    act = torch.stack([hover + 0.3, torch.zeros(4), -0.2 * torch.ones(4), torch.zeros(4)], 1)    # climb and tip forward: speed builds
    gate = envs[0].course.state.gate_pos[:, 0]
    for t in range(40):
        prev = envs[0].sim.pos.clone()
        r0, rh, r1 = (e.step(act)[2] for e in envs)
        rp = plain.step(act)[2]
        pos, v = envs[0].sim.pos, envs[0].sim.vel.norm(dim=1)
        prog = (gate - prev).norm(dim=1) - (gate - pos).norm(dim=1)
        live = envs[0].next_gate == 0
        assert torch.equal(rh, rp)
        assert torch.allclose((r0 - rh)[live], (0.5 * prog * v.clamp(max=30.0) / 20.0)[live], atol=1e-5)
        assert torch.allclose((r1 - rh)[live], (-0.02 * torch.relu(v - 1.0))[live], atol=1e-5)
    assert float(v.max()) > 2.0                                             # the speed cost was active


def test_graft_keeps_the_knob_last_when_inputs_are_added():
    """A knob checkpoint (knob = last actor column, with a nonzero weight) gaining actor_motion inputs: train.py grafts with
    keep_last, the new columns go in front of the knob, and actions are bit-identical for every knob value and any motion input.
    Without keep_last the knob weight would land on the first motion column (checked: actions then differ)."""
    a = RaceEnv(8, "cpu", _cfg(safety=True, safety_obs=4.0), TrackCfg(), seed=1)
    b = RaceEnv(8, "cpu", _cfg(safety=True, safety_obs=4.0, actor_motion=True), TrackCfg(), seed=1)
    extra = b.obs_dim - a.obs_dim
    assert extra > 0 and b.priv_dim == a.priv_dim
    torch.manual_seed(2)
    old = ActorCritic(a.obs_dim, a.priv_dim, raw_from=a.raw_from)
    with torch.no_grad():
        old.obs_norm.mean.normal_(); old.obs_norm.var.uniform_(0.5, 2)
        old.actor[0].weight[:, -1].normal_()                                   # the knob matters
    new = ActorCritic(b.obs_dim, b.priv_dim, raw_from=b.raw_from)
    sd, sd2 = old.state_dict(), {k: v.clone() for k, v in old.state_dict().items()}
    assert "actor.0.weight" in graft_wider_inputs(sd, new.state_dict(), keep_last=True)
    new.load_state_dict(sd)
    x = torch.randn(64, a.obs_dim - 1)
    motion = torch.randn(64, extra)
    with torch.no_grad():
        for s in (0.0, 0.3, 0.5, 1.0):
            k = torch.full((64, 1), 4.0 * (2 * s - 1))
            assert torch.equal(new.act_mean(torch.cat([x, motion, k], 1)), old.act_mean(torch.cat([x, k], 1)))
        graft_wider_inputs(sd2, new.state_dict())                             # appended after the knob: wrong
        new.load_state_dict(sd2)
        k = torch.full((64, 1), 4.0)
        assert not torch.equal(new.act_mean(torch.cat([x, motion, k], 1)), old.act_mean(torch.cat([x, k], 1)))


def test_safety_feature_values():
    """The knob column the networks see: raw s, or k (2s - 1); recorded flights imitated at s = 0.5 get 0.5 raw, 0 scaled."""
    from dronerl.env import safety_feature
    assert safety_feature(0.5, EnvCfg()) == 0.5 and safety_feature(0.25, EnvCfg()) == 0.25
    assert safety_feature(0.5, EnvCfg(safety_obs=4.0)) == 0.0 and safety_feature(1.0, EnvCfg(safety_obs=4.0)) == 4.0
    assert safety_feature(0.0, EnvCfg(safety_obs=4.0)) == -4.0
