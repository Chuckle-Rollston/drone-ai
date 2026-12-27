"""Network tests: the relational obstacle encoder's grafting, masking and symmetry, and the shared actor/critic pass (CPU)."""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dronerl.env import RaceEnv
from dronerl.ppo import ActorCritic, RelationalEncoder
from dronerl.track import TrackCfg

CKPT = os.path.join(ROOT, "checkpoints", "teacher_long.pt")
S, M, F = 65, 6, 10      # slot features start (raw_from 62 + phase one-hot), slots, features per slot


def states(n=512, seed=4):
    """Real observations from a long course with obstacles, after some random flying."""
    env = RaceEnv(n, "cpu", None, TrackCfg(), seed=seed)
    env.set_curriculum(1.0)
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    g = torch.Generator().manual_seed(seed)
    for _ in range(30):
        a = torch.rand(n, 4, generator=g) * 0.4 - 0.2
        a[:, 0] = env.sim.hover_action() + 0.1
        obs, priv, *_ = env.step(a)
    return obs, priv


@pytest.mark.skipif(not os.path.exists(CKPT), reason="no checkpoint")
def test_graft_reproduces_the_checkpoint_exactly():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    old = ActorCritic(**ck["hp"])
    old.load_state_dict(ck["net"])
    new = ActorCritic(**{**ck["hp"], "obst_enc": "pool+rel"})
    res = new.load_state_dict(ck["net"], strict=False)
    assert not res.unexpected_keys and res.missing_keys and all(k.startswith("rel.") for k in res.missing_keys)
    obs, priv = states()
    with torch.no_grad():
        assert torch.equal(old.act_mean(obs), new.act_mean(obs))
        assert torch.equal(old.value(priv), new.value(priv))
        mu, v = new.both(obs, priv)
        assert torch.equal(mu, old.act_mean(obs)) and torch.equal(v, old.value(priv))
    # and the new part does learn: its gradient is not zero
    mu, v = new.both(obs, priv)
    (mu.square().sum() + v.square().sum()).backward()
    assert new.rel.up[0].grad.abs().sum() > 0 and new.rel.up[1].grad.abs().sum() > 0


def test_both_matches_separate_calls():
    torch.manual_seed(0)
    net = ActorCritic(131, 137, raw_from=62, obst_enc="rel")
    for u in net.rel.up:
        torch.nn.init.normal_(u, std=0.1)
    obs, priv = states(128)
    with torch.no_grad():
        mu, v = net.both(obs, priv)
        torch.testing.assert_close(mu, net.act_mean(obs), rtol=0, atol=1e-6)
        torch.testing.assert_close(v, net.value(priv), rtol=0, atol=1e-6)


def _encoder():
    torch.manual_seed(1)
    enc = RelationalEncoder(S, 512)
    for u in enc.up:
        torch.nn.init.normal_(u, std=0.1)
    return enc


def test_switched_off_slots_are_ignored():
    enc = _encoder()
    obs, _ = states(256)
    off = obs[:, S + M * F:S + M * F + M] < 0.5
    assert off.any() and (~off).any()
    junk = obs.clone()
    noise = torch.randn(256, M, F) * 3
    junk[:, S:S + M * F] = torch.where(off[..., None], noise, junk[:, S:S + M * F].view(256, M, F)).reshape(256, -1)
    with torch.no_grad():
        torch.testing.assert_close(enc.trunk(junk), enc.trunk(obs), rtol=0, atol=1e-5)


def test_slot_order_does_not_matter():
    enc = _encoder()
    obs, _ = states(256)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    shuffled = obs.clone()
    shuffled[:, S:S + M * F] = obs[:, S:S + M * F].view(-1, M, F)[:, perm].reshape(len(obs), -1)
    shuffled[:, S + M * F:S + M * F + M] = obs[:, S + M * F:S + M * F + M][:, perm]
    with torch.no_grad():
        torch.testing.assert_close(enc.trunk(shuffled), enc.trunk(obs), rtol=0, atol=1e-5)


def test_pair_geometry_by_hand():
    """Two cylinders 4 m ahead, 1 m left and right of the line to a gate straight ahead, drone level: centre distance 2,
    surface gap 2 - 2 r, and the line passes between them."""
    enc = RelationalEncoder(S, 512)
    obs = torch.zeros(1, 137)
    obs[0, 6:15] = torch.eye(3).flatten()                          # level: world up is body z
    obs[0, 38:50] = torch.tensor([8.0, 0.0, 0.0]).repeat(4) / 10   # gate centre 8 m ahead
    r = 0.3
    for i, yy in enumerate((1.0, -1.0)):
        slot = torch.zeros(F)
        slot[4:7] = torch.tensor([4.0, yy, 1.5]) / 10
        slot[7:10] = torch.tensor([r, r, 1.5])
        obs[0, S + i * F:S + (i + 1) * F] = slot
        obs[0, S + M * F + i] = 1.0
    _, pf, neg, on, inv = enc.geometry(obs)
    p = pf[0, 0, 1]                                                # i = 0 (left), j = 1 (right)
    torch.testing.assert_close(p[0] * 5, torch.tensor(2.0), atol=1e-3, rtol=0)            # centre distance
    torch.testing.assert_close(p[1] * 2, torch.tensor(2.0 - 2 * r), atol=1e-3, rtol=0)    # surface gap
    torch.testing.assert_close(p[2:4] * 5, torch.tensor([1.0, -1.0]), atol=1e-4, rtol=0)  # lateral offsets (left +)
    torch.testing.assert_close(p[4] * 2, torch.tensor(1.0), atol=1e-4, rtol=0)            # line runs between them
    torch.testing.assert_close(p[5], torch.tensor(max(0.0, 1.5 - (2.0 - 2 * r))), atol=1e-3, rtol=0)
    assert pf[0, 0, 0, 4] == 0                                     # a slot is not "between" itself
    assert neg[0, 0, :2].eq(0).all() and neg[0, 0, 2:].lt(-1e3).all() and inv[0, 0] == 0.5


def test_gap_curriculum_courses_are_legal_and_have_gaps_on_the_line():
    from dronerl.courses import problems
    from dronerl.gaps import leg_ends
    from dronerl.track import Track
    t = Track(200, "cpu", TrackCfg(gap_share=1.0), seed=2)
    st = t.sample(torch.linspace(0, 1, 200))
    assert [b for i in range(200) for b in problems(st, i=i)] == []
    # find pairs independently: two cylinders of one leg on opposite sides of its straight line, close to its middle
    a, b, used = leg_ends(st)
    d = b - a
    u = d / d.norm(dim=-1, keepdim=True)
    c = st.cyl_xy.view(200, -1, 2, 2)                    # (N, G, 2 cylinders, xy)
    rel = c - a[:, :, None]
    side = rel[..., 0] * u[..., None, 1] - rel[..., 1] * u[..., None, 0]
    on = st.cyl_on.view(200, -1, 2).all(-1) & used
    pair = on & (side[..., 0] * side[..., 1] < 0) & (st.cyl_h.view(200, -1, 2) == 7.0).all(-1)
    width = (c[..., 0, :] - c[..., 1, :]).norm(dim=-1) - st.cyl_r.view(200, -1, 2).sum(-1)
    assert pair.sum() > 200                              # about half of the legs after the first
    assert width[pair].min() >= 1.2 - 1e-4 and width[pair].max() <= 3.0 + 1e-4
    mid_off = (side[..., 0] + side[..., 1]) / 2 - (st.cyl_r.view(200, -1, 2) * torch.tensor([1.0, -1.0])).sum(-1) / 2
    assert mid_off[pair].abs().max() <= 0.3 + 1e-3       # the straight line runs through the gap
    assert not st.box_on[pair].any()
    plain = Track(200, "cpu", TrackCfg(), seed=2)
    assert torch.equal(plain.state.gate_pos, t.state.gate_pos)   # the first draw: the curriculum only adds pairs, drawn last
