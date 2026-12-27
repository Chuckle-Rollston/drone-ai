"""Safety knob in the camera student (26 Dec 2026): the knob is the last column of MemStudent / CountStudent's vector input; a
checkpoint without it, widened by graft_knob (one zero column), flies bit-identically at every knob value; policies feed env.safety.
CPU only."""
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dronerl.env import EnvCfg, RaceEnv  # noqa: E402
from dronerl.student import (MEM_AGES, CountStudent, CountStudentPolicy, MemStudent, graft_knob, student_policy)  # noqa: E402
from dronerl.track import TrackCfg  # noqa: E402


def inputs(n=6, feat=256, k=len(MEM_AGES), vec=12):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(n, feat, generator=g), torch.randn(n, vec, generator=g), torch.randn(n, 256, generator=g),
            torch.randn(n, k, feat, generator=g), torch.rand(n, k, generator=g) < 0.5, torch.rand(n, k, generator=g) * 10)


def test_graft_knob_is_bit_identical_at_any_knob_value():
    torch.manual_seed(4)
    for cls in (MemStudent, CountStudent):
        old = cls()
        new = cls(knob=True)
        assert new.hp["knob"] is True and "knob" not in old.hp
        sd = old.state_dict()
        g = graft_knob(sd)
        assert sd["vec.0.weight"].shape[1] == 12 and g["vec.0.weight"].shape[1] == 13      # the input dict is left alone
        assert torch.equal(g["vec.0.weight"][:, -1], torch.zeros(64))
        new.load_state_dict(g)
        feat, vec, h, mem, valid, age = inputs()
        kw = {}
        if cls is CountStudent:
            kw["ctr"] = old.ctr(torch.tensor([0, 1, 2, 3, 4, 5]), torch.full((6,), 5))
        with torch.no_grad():
            a0, h0 = old.core(feat, vec, h, mem, valid, age, **kw)
            for s in (0.0, 0.37, 1.0):
                v = torch.cat([vec, torch.full((6, 1), s)], 1)
                a1, h1 = new.core(feat, v, h, mem, valid, age, **kw)
                assert torch.equal(a0, a1) and torch.equal(h0, h1)
                if cls is CountStudent:
                    p0, r0 = old.heads(h0, vec, feat)
                    p1, r1 = new.heads(h1, v, feat)
                    assert torch.equal(p0, p1) and torch.equal(r0, r1)
                # the training path (unroll over a window) agrees as well
                T = 4
                rs = torch.zeros(T, 6, dtype=torch.bool)
                mu0, _ = old.unroll(feat.expand(T, -1, -1), vec.expand(T, -1, -1), h, mem.expand(T, -1, -1, -1), valid.expand(T, -1, -1),
                                    age.expand(T, -1, -1), rs, **({k: x.expand(T, -1, -1) for k, x in kw.items()}))
                mu1, _ = new.unroll(feat.expand(T, -1, -1), v.expand(T, -1, -1), h, mem.expand(T, -1, -1, -1), valid.expand(T, -1, -1),
                                    age.expand(T, -1, -1), rs, **({k: x.expand(T, -1, -1) for k, x in kw.items()}))
                assert torch.equal(mu0, mu1)


def test_knob_column_reaches_the_net_once_trained():
    """A non-zero knob weight changes the action: the column is wired to the net (sanity check of the graft test above)."""
    torch.manual_seed(5)
    net = CountStudent(knob=True)
    with torch.no_grad():
        net.vec[0].weight[:, -1].normal_()
    feat, vec, h, mem, valid, age = inputs()
    ctr = net.ctr(torch.zeros(6, dtype=torch.long), torch.full((6,), 5))
    a = [net.core(feat, torch.cat([vec, torch.full((6, 1), s)], 1), h, mem, valid, age, ctr=ctr)[0] for s in (0.0, 1.0)]
    assert not torch.allclose(a[0], a[1])


def test_policy_feeds_env_safety_and_loading(tmp_path):
    torch.manual_seed(6)
    net = CountStudent(knob=True).eval()
    p = tmp_path / "k.pt"
    torch.save(dict(net=net.state_dict(), hp=net.hp, kind="student"), p)
    pol = student_policy(str(p), "cpu", safety=0.3)
    assert pol.env_overrides == dict(safety=True, safety_fixed=0.3)
    assert student_policy(str(p), "cpu").env_overrides == dict(safety=True)
    env = RaceEnv(3, "cpu", EnvCfg(safety=True, safety_fixed=0.3), TrackCfg(fixed_gates=3, numbers=True), seed=1, auto_reset=False)
    pol.reset(env)
    v = pol.inputs()
    assert v.shape == (3, 13) and torch.allclose(v[:, -1], torch.full((3,), 4 * (2 * 0.3 - 1)))       # 4 (2s - 1) = -1.6
    assert pol(env, None).shape == (3, 4)
    old = CountStudent().eval()                                            # a checkpoint without the knob: unchanged path
    q = tmp_path / "o.pt"
    torch.save(dict(net=old.state_dict(), hp=old.hp, kind="student"), q)
    po = student_policy(str(q), "cpu", safety=0.3)
    assert not hasattr(po, "env_overrides")
    po.reset(env)
    assert po.inputs().shape == (3, 12)


def test_distill_knob_from_a_pre_knob_student(tmp_path):
    """scripts/distill.py --knob --init <student without the knob> with a knob teacher: grafts, trains a step, saves knob=True."""
    from dronerl.ppo import ActorCritic
    env = RaceEnv(2, "cpu", EnvCfg(safety=True), TrackCfg(fixed_gates=3), seed=0)
    t = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from)
    torch.save(dict(net=t.state_dict(), hp=t.hp, env_cfg=vars(EnvCfg(safety=True))), tmp_path / "teacher.pt")
    s = CountStudent()
    torch.save(dict(net=s.state_dict(), hp=s.hp, kind="student"), tmp_path / "student.pt")
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "distill.py"), "--name", "k", "--arch", "count", "--knob", "--init",
           str(tmp_path / "student.pt"), "--teacher", str(tmp_path / "teacher.pt"), "--long", "--long-share", "1", "--track", "fixed_gates=3",
           "--envs", "4", "--horizon", "4", "--iters", "1", "--chunks", "1", "--epochs", "1", "--warm", "0", "--eval-every", "1000",
           "--eval-episodes", "2", "--device", "cpu", "--max-gates", "4"]
    r = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
    assert "knob grafted onto" in r.stdout
    ck = torch.load(tmp_path / "runs" / "k" / "last.pt", map_location="cpu", weights_only=False)
    assert ck["hp"]["knob"] is True and ck["net"]["vec.0.weight"].shape[1] == 13
    t2 = ActorCritic(env.obs_dim - 1, env.priv_dim - 1, raw_from=env.raw_from)          # a teacher without the knob is refused
    torch.save(dict(net=t2.state_dict(), hp=t2.hp, env_cfg=vars(EnvCfg())), tmp_path / "plain.pt")
    bad = subprocess.run([str(tmp_path / "plain.pt") if c == str(tmp_path / "teacher.pt") else "k2" if c == "k" else c for c in cmd],
                         cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode != 0 and "not trained with the safety knob" in bad.stdout + bad.stderr
