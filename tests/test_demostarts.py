"""Demo starts and the behaviour-cloning regulariser. Gap geometry is checked on hand-built layouts; resets against the recorded flight."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from flying import fly, gap_course, random_course

from dronerl.demostarts import DemoStarts, gap_crossings, start_weights
from dronerl.env import EnvCfg, RaceEnv
from dronerl.flights import observations
from dronerl.ppo import PPO, ActorCritic, PPOCfg
from dronerl.track import TrackCfg

NAN = [math.nan] * 4


def layout(cyl=(), box=()):
    return dict(cylinders=np.array(list(cyl) or np.zeros((0, 4)), dtype=np.float32).reshape(-1, 4),
                boxes=np.array(list(box) or np.zeros((0, 7)), dtype=np.float32).reshape(-1, 7))


def line(y=0.0, z=1.0, x0=-2.0, x1=2.0, n=41):
    x = np.linspace(x0, x1, n)
    return np.stack([x, np.full(n, y), np.full(n, z)], 1)


def test_gap_between_two_cylinders():
    c = layout([(0, 1.5, 0.3, 3.0), (0, -1.5, 0.3, 3.0)])      # surfaces 2.4 m apart across the x axis
    g = gap_crossings(line(), c)
    assert g.sum() == 1 and np.nonzero(g)[0][0] == 19            # x goes from -0.1 to 0.1 in step 19 -> 20 (x = 0 between samples)
    assert gap_crossings(line(y=3.0), c).sum() == 0              # beside the pair, not between
    assert gap_crossings(line(z=3.5), c).sum() == 0              # over the tops
    assert gap_crossings(line(), c, max_gap=2.0).sum() == 0      # too wide to count as a gap
    assert gap_crossings(line(), layout([(0, 1.5, 0.3, 3.0), NAN])).sum() == 0   # one obstacle: no gap


def test_gap_under_a_floating_box():
    box = (0.0, 0.0, 2.5, 0.4, 1.0, 0.5, 0.0)                    # bottom at 2.0 m
    assert gap_crossings(line(z=1.0), layout(box=[box])).sum() == 9   # under its footprint |x| < 0.4: x = -0.3 .. 0.5 in 0.1 steps
    assert gap_crossings(line(z=2.6), layout(box=[box])).sum() == 0
    ground = (0.0, 0.0, 0.5, 0.4, 1.0, 0.5, 0.0)
    assert gap_crossings(line(z=1.5), layout(box=[ground])).sum() == 0


@pytest.fixture(scope="module")
def flights():
    return [fly(random_course(6, seed=5)).flight(), fly(gap_course("1.5", 0), max_ticks=600).flight()]


def test_weights_favour_the_seconds_before_gates(flights):
    f = flights[0]
    w = start_weights(f, gap_weight=0.0, gate_weight=1.0, horizon=0.5)
    passed = np.nonzero(np.diff(np.concatenate([f.next_gate, [f.gates]])))[0]
    for t in passed:
        assert (w[max(0, t - 49):t + 1] == 2.0).all()            # 0.5 s up to the pass
    assert (w[np.asarray(f.next_gate) >= f.n_gates] == 0).all()  # after the last gate there is nothing left to learn from
    assert set(np.unique(w)) <= {0.0, 1.0, 2.0}


def test_demo_reset_puts_the_recorded_state_into_the_env(flights):
    f = flights[0]
    cfg = TrackCfg(max_gates=4, pad_gates=f.n_gates)
    env = RaceEnv(4, "cpu", EnvCfg(push_prob=0.0), cfg, seed=3, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    ds = DemoStarts([f], "cpu", env.course.cols, env.sim.get_state().shape[1])
    env.demo, env.demo_prob = ds, 1.0
    keep_state, keep_obs = env.sim.get_state()[[0, 3]].clone(), env.observe()[0][[0, 3]].clone()
    mask = torch.tensor([False, True, True, False])
    env.reset_mask(mask)
    assert env.from_demo.tolist() == [False, True, True, False]
    assert torch.equal(env.sim.get_state()[[0, 3]], keep_state) and torch.equal(env.observe()[0][[0, 3]], keep_obs)
    # which samples were drawn: find them by position, then compare everything a policy sees
    (rec_obs, _), = observations([f])
    obs = env.observe()[0]
    for i in (1, 2):
        t = int(np.argmin(np.abs(f.pos - env.sim.pos[i].numpy()).sum(1)))
        assert np.array_equal(f.pos[t], env.sim.pos[i].numpy())
        assert int(env.next_gate[i]) == f.next_gate[t] and int(env.steps[i]) == f.steps[t]
        assert torch.equal(obs[i], rec_obs[t])                    # level 0 and nominal quad: identical observation
    # the flight continues under the env's own rules from there
    for _ in range(5):
        env.step(torch.zeros(4, 4))


def test_demo_episodes_stay_out_of_the_curriculum_stats(flights):
    f = flights[0]
    env = RaceEnv(64, "cpu", EnvCfg(push_prob=0.0), TrackCfg(max_gates=4, pad_gates=f.n_gates), seed=1)
    env.demo = DemoStarts([f], "cpu", env.course.cols, env.sim.get_state().shape[1])
    env.demo_prob = 0.5
    env.reset_mask(torch.ones(64, dtype=torch.bool))
    n_demo = int(env.from_demo.sum())
    assert 15 < n_demo < 49
    for _ in range(150):
        env.step(torch.tensor([[-1.0, 0.0, 0.0, 0.0]]).expand(64, 4))   # idle: everything falls and crashes
    s = env.pop_stats()
    assert s["demo_episodes"] >= n_demo and s["episodes"] >= 64 - n_demo
    assert s["crash"] == 1.0


def test_bc_regulariser_pulls_the_policy_to_the_recorded_commands(flights):
    torch.manual_seed(0)
    env = RaceEnv(32, "cpu", EnvCfg(push_prob=0.0), TrackCfg(max_gates=4, pad_gates=max(f.n_gates for f in flights)), seed=2)
    obs = torch.cat([o for o, _ in observations(flights)])
    act = torch.cat([torch.as_tensor(f.action) for f in flights])
    errs = {}
    for coef in (0.0, 5.0):
        torch.manual_seed(0)
        net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from)
        ppo = PPO(env, net, PPOCfg(horizon=8, minibatches=2, epochs=2))
        ppo.bc_obs, ppo.bc_act, ppo.bc_coef, ppo.bc_batch = obs, act, coef, 512
        before = (net.act_mean(obs) - act).square().sum(-1).mean().item()
        for _ in range(6):
            m = ppo.update(ppo.collect())
        errs[coef] = (net.act_mean(obs) - act).square().sum(-1).mean().item()
        assert ("bc_loss" in m) == (coef > 0)
    assert errs[5.0] < 0.5 * before and errs[5.0] < 0.5 * errs[0.0]


def test_demo_reset_with_route_observation_matches_the_recorded_course(flights):
    """With the route observation on, a demo reset also switches the env's reference route to the recorded course: the observation
    equals one rebuilt from the recording on an env built for that course alone; other envs keep theirs bit-identical."""
    f = flights[0]
    ecfg = EnvCfg(push_prob=0.0, route_obs=3)
    env = RaceEnv(4, "cpu", ecfg, TrackCfg(max_gates=4, pad_gates=f.n_gates, ref_inflate=0.5), seed=3, auto_reset=False)
    env.fixed_difficulty = 0.0
    env.reset_mask(torch.ones(4, dtype=torch.bool))
    env.demo, env.demo_prob = DemoStarts([f], "cpu", env.course.cols, env.sim.get_state().shape[1]), 1.0
    keep_ref, keep_obs = env.course.ref[[0, 3]].clone(), env.observe()[0][[0, 3]].clone()
    env.reset_mask(torch.tensor([False, True, True, False]))
    assert torch.equal(env.course.ref[[0, 3]], keep_ref) and torch.equal(env.observe()[0][[0, 3]], keep_obs)
    (rec_obs, _), = observations([f], env_cfg=ecfg, track_kw=dict(ref_inflate=0.5))
    obs = env.observe()[0]
    assert rec_obs.shape[1] == obs.shape[1] == 131 + 9
    for i in (1, 2):
        t = int(np.argmin(np.abs(f.pos - env.sim.pos[i].numpy()).sum(1)))
        assert torch.allclose(obs[i], rec_obs[t], atol=1e-5)


def test_online_and_offline_experts_combine(flights):
    """One BC weight for both sources: an online expert (constant command on every visited state) and recorded pairs. With both,
    the policy moves toward each on its own states; with bc_coef 0 neither term acts."""
    env = RaceEnv(32, "cpu", EnvCfg(push_prob=0.0), TrackCfg(max_gates=4, pad_gates=max(f.n_gates for f in flights)), seed=2)
    obs = torch.cat([o for o, _ in observations(flights)])
    act = torch.cat([torch.as_tensor(f.action) for f in flights])
    target = torch.tensor([0.2, 0.1, -0.1, 0.0])
    res = {}
    for coef in (0.0, 5.0):
        torch.manual_seed(0)
        net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from)
        ppo = PPO(env, net, PPOCfg(horizon=8, minibatches=2, epochs=2))
        ppo.bc_obs, ppo.bc_act, ppo.bc_coef, ppo.bc_batch = obs, act, coef, 512
        ppo.expert = lambda e, o: (target.expand(e.n, 4), torch.ones(e.n))
        b_off = (net.act_mean(obs) - act).square().sum(-1).mean().item()
        b_on = (net.act_mean(ppo.obs) - target).square().sum(-1).mean().item()
        for _ in range(6):
            m = ppo.update(ppo.collect())
        res[coef] = ((net.act_mean(obs) - act).square().sum(-1).mean().item() / b_off,
                     (net.act_mean(ppo.obs) - target).square().sum(-1).mean().item() / b_on, m)
    assert res[5.0][0] < 0.6 and res[5.0][2]["bc"] > 0 and "bc_loss" in res[5.0][2]
    assert res[5.0][0] < res[0.0][0] and res[5.0][1] < res[0.0][1]
    assert "bc_loss" not in res[0.0][2]


def test_decision_window_weights_cover_the_approach_to_the_gate_before_a_gap():
    """Hand-built flight: straight line at 10 m/s, gate passes at steps 100 and 300, a gap crossed at step 150 (0.5 s after the first
    gate) and none after the second. The window is 8 m (80 steps) before gate 1 to 0.3 s after it, nothing around gate 2."""
    from types import SimpleNamespace

    class F(SimpleNamespace):
        def __len__(self):
            return T
    T = 400
    pos = np.stack([np.arange(T) * 0.1, np.zeros(T), np.ones(T)], 1)
    ng = np.where(np.arange(T) < 100, 0, np.where(np.arange(T) < 300, 1, 2))
    # one pair across the path at x = 15.05 (between samples 150 and 151), surfaces 2 m apart
    course = layout([(15.05, 1.3, 0.3, 3.0), (15.05, -1.3, 0.3, 3.0)])
    f = F(pos=pos, final_state=np.concatenate([[T * 0.1, 0, 1], np.zeros(10)]), next_gate=ng, gates=2, n_gates=3,
          outcome="success", course=course)
    assert gap_crossings(np.concatenate([pos, [[T * 0.1, 0, 1]]]), course).nonzero()[0].tolist() == [150]
    w = start_weights(f, gap_weight=0.0, decision_weight=1.0, base=0.0)
    on = np.nonzero(w)[0]
    # passed[t] marks the command that moves next_gate on: t = 99 (to gate 1) and 299
    assert on[0] == 99 - 80 and on[-1] == 99 + 30 and len(on) == 80 + 31


def test_demo_reset_restores_sliding_gates_and_moving_obstacles_at_the_recorded_time(flights):
    """A recorded flight on a course whose gate 2 slides, a cylinder moves and a box bobs: after a demo reset at sample t the gate,
    the cylinder and the box stand where their sinusoids put them at time steps[t] * 0.01 s (computed here in float64), not at
    time 0 and not frozen. Earlier demo resets stopped every moving obstacle and dropped gate motion altogether."""
    from dronerl.flights import Flight, save_flight, load_flight
    import dataclasses
    import tempfile
    f = flights[0]
    c = dict(f.course)
    G, nb, nc = len(c["gate_yaw"]), len(c["boxes"]), len(c["cylinders"])
    gm = np.zeros((G, 5), np.float32)
    gm[2] = (0.0, 1.2, 0.3, 2 * math.pi / 3, 0.3)          # gate 3 (index 2): sideways 1.2 m and up 0.3 m, period 3 s
    cm = np.zeros((nc, 4), np.float32)
    k = int(np.nonzero(~np.isnan(c["cylinders"]).any(1))[0][0])
    cm[k] = (0.8, -0.5, 1.1, -0.7)
    c["boxes"] = np.array(c["boxes"]) if nb else np.zeros((0, 7), np.float32)
    c["boxes"] = np.concatenate([c["boxes"], np.array([[50.0, 50.0, 3.0, 0.5, 0.5, 0.4, 0.0]], np.float32)]) if nb < G else c["boxes"]
    b = int(np.nonzero(~np.isnan(c["boxes"]).any(1))[0][0])
    bz = np.zeros((len(c["boxes"]), 3), np.float32)
    bz[b] = (0.6, 1.7, 0.4)
    c.update(gate_motion=gm, cyl_motion=cm, box_motion=np.zeros((len(c["boxes"]), 4), np.float32), box_zmotion=bz)
    g = dataclasses.replace(f, course=c)
    with tempfile.TemporaryDirectory() as d:                 # the new fields survive the file format
        p = os.path.join(d, "x.npz")
        save_flight(p, g)
        g = load_flight(p)
    assert np.array_equal(g.course["gate_motion"], gm) and np.array_equal(g.course["box_zmotion"], bz)
    from dronerl.courses import from_arrays
    still = {k: v for k, v in c.items() if not k.endswith("motion")}        # training courses: moving state, nothing moves
    env = RaceEnv(8, "cpu", EnvCfg(push_prob=0.0), TrackCfg(layout=from_arrays([still], moving=True)), seed=4, auto_reset=False)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(8, dtype=torch.bool))
    env.demo, env.demo_prob = DemoStarts([g], "cpu", env.course.cols, env.sim.get_state().shape[1]), 1.0
    env.reset_mask(torch.ones(8, dtype=torch.bool))
    st = env.course.state
    for i in range(8):
        t = int(env.steps[i]) * 0.01
        assert int(env.steps[i]) in set(np.asarray(f.steps).tolist())
        ph = float(gm[2, 3]) * t + float(gm[2, 4])
        want = np.asarray(c["gate_pos"][2], np.float64) + np.asarray(gm[2, :3], np.float64) * math.sin(ph)
        assert np.allclose(st.gate_pos[i, 2].numpy(), want, atol=1e-4)
        assert np.array_equal(st.gate_pos[i, 0].numpy(), np.asarray(c["gate_pos"][0], np.float32))     # standing gate unchanged
        a = cm[k]
        want = np.asarray(c["cylinders"][k, :2], np.float64) + np.asarray(a[:2], np.float64) * math.sin(float(a[2]) * t + float(a[3]))
        assert np.allclose(st.cyl_xy[i, k].numpy(), want, atol=1e-4)
        want = float(c["boxes"][b, 2]) + 0.6 * math.sin(1.7 * t + 0.4)
        assert abs(float(st.box_pos[i, b, 2]) - want) < 1e-4
    assert len(set(env.steps.tolist())) > 1                  # several different times were checked


def test_sliding_gate_and_bobbing_course_round_trips_through_to_arrays():
    from dronerl.courses import from_arrays, to_arrays
    from dronerl.track import Track
    tr = Track(16, "cpu", TrackCfg(gen=1, fixed_gates=6, mg_share=1.0, mg_gates=0.8, vmove_share=1.0), seed=7)
    st = tr.sample(torch.ones(16))
    i = next(j for j in range(16) if bool((st.gate_mv[j, :, :3] != 0).any()) and bool((st.box_zmv[j, :, 0] != 0).any()))
    c = to_arrays(st, i)
    assert "gate_motion" in c and "box_zmotion" in c
    back = from_arrays([c])
    n = int(st.n_gates[i])
    t = torch.tensor([[1.37]])
    from dronerl.track import gate_motion_at, zmotion_at
    assert torch.allclose(gate_motion_at(back.gate_c, back.gate_mv, t)[0][0, :n], gate_motion_at(st.gate_c, st.gate_mv, t)[0][i, :n], atol=1e-6)
    bob = st.box_zmv[i, :, 0] != 0
    zb = zmotion_at(back.box_cz, back.box_zmv, t)[0][0][:len(bob)]
    zs = zmotion_at(st.box_cz, st.box_zmv, t)[0][i]
    assert torch.allclose(zb[bob[:len(zb)]], zs[:len(zb)][bob[:len(zb)]], atol=1e-6)
