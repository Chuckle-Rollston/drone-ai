"""distill --mem-grad (27 Dec 2026): memory features rebuilt from gradient-carrying encodings (student.replay_memory)."""
import torch

from dronerl.student import FRAME_EVERY, MEM_AGES, MemStudent, replay_memory


def test_replay_memory_by_hand():
    """3 slots, 1 feature, 3 frames. Start buffer [10, 20, 30]; frame 0 (value 1) stored in nothing, frame 1 (2) in slot 0,
    frame 2 (3) in slot 2. Each frame covers FRAME_EVERY steps and the buffer is read after that frame's store."""
    m0 = torch.tensor([[[10.], [20.], [30.]]])
    f = torch.tensor([[[1.]], [[2.]], [[3.]]])
    put = torch.zeros(3, 1, 3, dtype=torch.bool)
    put[1, 0, 0] = True
    put[2, 0, 2] = True
    T = 3 * FRAME_EVERY
    slot = torch.zeros(T, 1, 2, dtype=torch.long)
    slot[..., 0] = 0                                  # reads slot 0 and slot 2 at every step
    slot[..., 1] = 2
    out = replay_memory(m0, f, put, slot)[:, 0, :, 0]
    want = [[10., 30.]] * FRAME_EVERY + [[2., 30.]] * FRAME_EVERY + [[2., 3.]] * FRAME_EVERY
    assert out.tolist() == want


def _unroll_loss(net, old_img, new_img, valid, detach_old):
    T, B, K, S = 2 * FRAME_EVERY, old_img.shape[0], len(MEM_AGES), old_img.shape[1]
    m0 = net.encode(old_img.flatten(0, 1)).view(B, S, -1)
    m0 = m0.detach() if detach_old else m0
    f = net.encode(new_img.flatten(0, 1)).view(2, B, -1)
    put = torch.zeros(2, B, S, dtype=torch.bool)      # nothing new is stored, so memory = the start buffer
    slot = torch.arange(K)[None, None].expand(T, B, K) % S
    mem = replay_memory(m0, f, put, slot)
    g = torch.Generator().manual_seed(1)
    vec = torch.randn(T, B, net.vec[0].in_features, generator=g)
    age = torch.tensor(MEM_AGES, dtype=torch.float32)[None, None].expand(T, B, K)
    mu, _ = net.unroll(f.repeat_interleave(FRAME_EVERY, 0), vec, torch.zeros(B, net.hp["hidden"]), mem,
                       valid.expand(T, B, K), age, torch.zeros(T, B, dtype=torch.bool))
    net.zero_grad()
    mu.square().mean().backward()
    return torch.cat([p.grad.flatten() for p in net.cnn.parameters()])


def test_gradient_reaches_the_encoder_through_old_frames():
    """With the old frames valid, the encoder gradient with the start buffer in the graph differs from the detached one (the old-frame
    path adds to it); with every old frame missing, both are equal (a missing frame must have no influence, gradients included)."""
    torch.manual_seed(0)
    net = MemStudent(hidden=64)
    g = torch.Generator().manual_seed(2)
    old = torch.randint(0, 256, (2, 10, 96, 96, 3), generator=g, dtype=torch.uint8)
    new = torch.randint(0, 256, (2, 2, 96, 96, 3), generator=g, dtype=torch.uint8).transpose(0, 1).contiguous()
    on = torch.ones(1, 1, len(MEM_AGES), dtype=torch.bool)
    ga, gd = _unroll_loss(net, old, new, on, False), _unroll_loss(net, old, new, on, True)
    assert (ga - gd).abs().max() > 1e-6 * ga.abs().max()
    off = torch.zeros_like(on)
    ga, gd = _unroll_loss(net, old, new, off, False), _unroll_loss(net, old, new, off, True)
    assert torch.allclose(ga, gd, atol=1e-7)
