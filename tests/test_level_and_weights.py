"""Level courses (TrackCfg.level_share), the loop-step loss weight and weighted MSE (student.py), height drift (gaps.py).
Expected values from hand geometry and hand arithmetic."""
import math

import torch

from dronerl.gaps import height_drift
from dronerl.student import loop_step_weight, weighted_mse
from dronerl.track import Track, TrackCfg, TrackState


def _course(cfg, n=64, seed=3):
    t = Track(n, "cpu", cfg, seed=seed)
    t.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    return t.state


def test_level_share_zero_is_bit_identical():
    a = _course(TrackCfg())
    b = _course(TrackCfg(level_share=0.0))
    for k, v in vars(a).items():
        assert torch.equal(v, getattr(b, k)), k


def test_level_courses_one_height_and_gentle_turns():
    st = _course(TrackCfg(level_share=1.0, level_turn_deg=20.0))
    for i in range(len(st.n_gates)):
        n = int(st.n_gates[i])
        z = st.gate_pos[i, :n, 2]
        assert float((z - z[0]).abs().max()) < 1e-6
        p = torch.cat((st.start_pos[i:i + 1, :2], st.gate_pos[i, :n, :2])).double()
        d = p[1:] - p[:-1]
        h = torch.atan2(d[:, 1], d[:, 0])
        turn = torch.remainder(h[1:] - h[:-1] + math.pi, 2 * math.pi) - math.pi
        # legs run from gate to gate; the first leg starts at the jittered start (0.3 m), so allow 3 deg for it
        assert float(turn.abs().max()) <= math.radians(20.0 + 3.0), (i, turn)


def test_level_share_mixes():
    st = _course(TrackCfg(level_share=0.5), n=400)
    real = torch.arange(st.gate_pos.shape[1])[None] < st.n_gates[:, None]
    z = st.gate_pos[..., 2]
    flat = ((z - z[:, :1]).abs().masked_fill(~real, 0).amax(1) < 1e-6) & (st.n_gates >= 3)
    assert 0.35 < float(flat.float().mean()) < 0.65


def _loop_state():
    # 5 gate columns: gates 0, 1, 1 again (power loop), 2; column 4 unused
    G = 5
    pos = torch.tensor([[[8.0, 0, 2], [20, 0, 2], [20, 0, 2], [32, 0, 2], [0, 0, -500]]])
    z = torch.zeros(1, G)
    return TrackState(gate_pos=pos, gate_yaw=z.clone(), cyl_xy=torch.zeros(1, 2 * G, 2), cyl_r=torch.full((1, 2 * G), 0.2),
                      cyl_h=torch.ones(1, 2 * G), cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool), box_pos=torch.zeros(1, G, 3),
                      box_half=torch.full((1, G, 3), 0.1), box_yaw=z.clone(), box_on=torch.zeros(1, G, dtype=torch.bool),
                      start_pos=torch.tensor([[0.0, 0, 1.25]]), start_yaw=torch.zeros(1), n_gates=torch.tensor([4]),
                      gate_last=torch.tensor([[0.0, 0, 0, 1, 0]]))


def test_loop_step_weight_only_on_the_second_visit_leg():
    st = _loop_state()
    st = TrackState(**{k: v.expand(6, *v.shape[1:]).clone() for k, v in vars(st).items()})
    ng = torch.tensor([0, 1, 2, 3, 4, 9])           # heading for gate 0, 1, the second visit of 1, 2, finished, out of range
    w = loop_step_weight(st, ng, 3.0)
    assert w.tolist() == [1.0, 1.0, 3.0, 1.0, 1.0, 1.0]
    assert w.dtype == torch.float32


def test_weighted_mse_by_hand():
    pred = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])        # (T=1, N=2, 2)
    tgt = torch.zeros(1, 2, 2)
    assert abs(float(weighted_mse(pred, tgt, torch.ones(1, 2))) - 0.5) < 1e-7   # plain mean: (1 + 0) / 2
    assert abs(float(weighted_mse(pred, tgt, torch.tensor([[3.0, 1.0]]))) - 0.75) < 1e-7   # (3 * 1 + 1 * 0) / 4
    x, y = torch.randn(7, 5, 4), torch.randn(7, 5, 4)
    assert torch.allclose(weighted_mse(x, y, torch.full((7, 5), 2.0)), (x - y).square().mean())


def test_height_drift_constant_offset():
    st = _loop_state()                                    # gates on the x axis facing +x, centres at z = 2
    T = 400
    x = torch.linspace(0, 40, T)
    pos = torch.stack([x, torch.zeros(T), torch.full((T,), 2.3)], -1)[:, None]      # flies 0.3 m high all the way
    gp = (x[:, None] > torch.tensor([8.0, 20.0, 20.0, 32.0])).sum(1)[:, None]     # gates passed so far (the repeat counted at once)
    live = torch.ones(T, 1, dtype=torch.bool)
    d = height_drift(pos, live, gp, st, torch.tensor([0]), gates=(1, 3), before=0.5, tol=0.3)
    assert abs(d - 0.3) < 1e-5
