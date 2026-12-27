"""student.widen_hidden: a CountStudent widened from GRU width H to a larger width must produce exactly the original network's outputs
(actions, aux, pass and read heads) over a recurrent rollout, and the new units must still receive gradients. The reference is the
unwidened network itself, run independently. CPU, PyTorch unroll path."""
import torch

from dronerl.student import CTR_DIM, KNOB_DIM, VEC_DIM, CAM_DIM, CountStudent, widen_hidden


def _nets(H=64, new=128, seed=0):
    torch.manual_seed(seed)
    old = CountStudent(hidden=H, knob=True).eval()
    sd = widen_hidden(old.state_dict(), new, torch.Generator().manual_seed(1))
    wide = CountStudent(hidden=new, knob=True).eval()
    wide.load_state_dict(sd)                                     # strict: same keys, shapes fit
    return old, wide


def _inputs(T=12, B=5, K=5, feat=256, seed=3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    vec = r(T, B, VEC_DIM + CAM_DIM + KNOB_DIM)
    mem = r(T, B, K, feat)
    valid = torch.rand(T, B, K, generator=g) > 0.4
    age = torch.rand(T, B, K, generator=g) * 10
    reset = torch.rand(T, B, generator=g) > 0.85
    ctr = r(T, B, CTR_DIM)
    return r(T, B, feat), vec, mem, valid, age, reset, ctr


def test_widened_student_matches_original_rollout():
    old, wide = _nets()
    feat, vec, mem, valid, age, reset, ctr = _inputs()
    with torch.no_grad():
        a0, h0 = old.unroll(feat, vec, torch.zeros(5, 64), mem, valid, age, reset, ctr)
        a1, h1 = wide.unroll(feat, vec, torch.zeros(5, 128), mem, valid, age, reset, ctr)
        assert torch.allclose(a0, a1, atol=1e-5), (a0 - a1).abs().max()
        assert torch.allclose(h0, h1[..., :64], atol=1e-5)          # old units: same state
        assert h1[..., 64:].abs().max() > 1e-3                      # new units carry state
        assert torch.allclose(old.aux(h0), wide.aux(h1), atol=1e-5)
        p0, r0 = old.heads(h0, vec, feat)
        p1, r1 = wide.heads(h1, vec, feat)
        assert torch.allclose(p0, p1, atol=1e-5) and torch.allclose(r0, r1, atol=1e-5)
        # step-by-step core() with the counter input agrees with the original too
        h_o, h_w = torch.zeros(5, 64), torch.zeros(5, 128)
        for t in range(feat.shape[0]):
            y_o, h_o = old.core(feat[t], vec[t], h_o, mem[t], valid[t], age[t], ctr[t])
            y_w, h_w = wide.core(feat[t], vec[t], h_w, mem[t], valid[t], age[t], ctr[t])
            assert torch.allclose(y_o, y_w, atol=1e-5)


def test_new_units_receive_gradients():
    _, wide = _nets()
    wide.train()
    feat, vec, mem, valid, age, reset, ctr = _inputs()
    a, h = wide.unroll(feat, vec, torch.zeros(5, 128), mem, valid, age, reset, ctr)
    (a.pow(2).mean() + wide.aux(h).pow(2).mean()).backward()
    assert wide.head[0].weight.grad[:, 64:128].abs().max() > 0      # the zero read-out columns of the new units learn
    assert wide.aux[0].weight.grad[:, 64:].abs().max() > 0


def test_old_units_do_not_read_new_units():
    _, wide = _nets()
    whh = wide.gru.weight_hh
    for gate in whh.chunk(3, 0):
        assert gate[:64, 64:].abs().max() == 0
