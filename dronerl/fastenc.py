"""Fused forward/backward of the actor's and critic's pooled ObstacleEncoders (ppo.ObstacleEncoder) for MPS.

Both encoders read the same per-slot input (the critic's input begins with the actor's), so their first layers run as one
GEMM with the two weight matrices stacked, and their second layers as one batched GEMM. Pooling (ELU, mask, max and mean over
the slots) and its backward are one Metal kernel each, instead of about a dozen elementwise and reduction passes over
(B*6, 96) tensors. The backward is written by hand; weight gradients, whose reduction runs over all B*6 rows, are summed from
row chunks with one batched GEMM (one GEMM with a ~150k-long reduction is several times slower on MPS).

Values equal the reference to float rounding (summation order differs); the max gradient follows torch.amax's rule, split
evenly between tied maxima. Enabled through metal.use_fused (DRONERL_FUSED=0 restores the reference modules).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .metal import library

M, W = 6, 96            # slots, encoder width (ObstacleEncoder defaults; the fused path checks them)

_SRC = """
// z2: (B, M, 2W) second-layer pre-activations, groups [actor | critic]; on: (B, M) slot flags.
// pool: (B, 2, 2W/2*2) = per group [max_m e, mean_m e] with e = elu(z2) * on.
kernel void pool_fwd(device float* pool [[buffer(0)]], constant float* z2 [[buffer(1)]], constant float* on [[buffer(2)]],
                     constant int& total [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    if ((int)t >= total) return;
    const int k = t % (2 * W), b = t / (2 * W), g = k / W, u = k % W;
    float mx = -INFINITY, sm = 0.0f;
    for (int m = 0; m < M; ++m) {
        const float z = z2[(b * M + m) * 2 * W + k];
        const float h = z > 0.0f ? z : exp(z) - 1.0f;
        const float e = h * on[b * M + m];
        mx = max(mx, e);
        sm += e;
    }
    pool[(b * 2 + g) * 2 * W + u] = mx;
    pool[(b * 2 + g) * 2 * W + W + u] = sm / (float)M;
}

// gpool: gradient of pool; writes gz2 = d loss / d z2.
kernel void pool_bwd(device float* gz2 [[buffer(0)]], constant float* z2 [[buffer(1)]], constant float* on [[buffer(2)]],
                     constant float* gpool [[buffer(3)]], constant int& total [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if ((int)t >= total) return;
    const int k = t % (2 * W), b = t / (2 * W), g = k / W, u = k % W;
    float e[M], d[M];
    float mx = -INFINITY;
    for (int m = 0; m < M; ++m) {
        const float z = z2[(b * M + m) * 2 * W + k];
        const float ez = exp(z);
        const float h = z > 0.0f ? z : ez - 1.0f;
        const float o = on[b * M + m];
        e[m] = h * o;
        d[m] = (z > 0.0f ? 1.0f : ez) * o;     // d e / d z
        mx = max(mx, e[m]);
    }
    float cnt = 0.0f;
    for (int m = 0; m < M; ++m) cnt += e[m] == mx ? 1.0f : 0.0f;
    const float gmax = gpool[(b * 2 + g) * 2 * W + u] / cnt, gmean = gpool[(b * 2 + g) * 2 * W + W + u] / (float)M;
    for (int m = 0; m < M; ++m)
        gz2[(b * M + m) * 2 * W + k] = ((e[m] == mx ? gmax : 0.0f) + gmean) * d[m];
}

// gz1 = gh1 * elu'(z1), elementwise.
kernel void elu_bwd(device float* gz [[buffer(0)]], constant float* z [[buffer(1)]], constant float* gh [[buffer(2)]],
                    constant int& total [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    if ((int)t >= total) return;
    const float v = z[t];
    gz[t] = gh[t] * (v > 0.0f ? 1.0f : exp(v));
}
"""


def _lib():
    return library("fastenc", f"#define M {M}\n#define W {W}\n" + _SRC)


def _wgrad(g, x):
    """g^T x (out, in) for long row counts: sum over row chunks of one batched GEMM."""
    R = g.shape[0]
    for c in (48, 32, 24, 16, 12, 8, 6, 4, 3, 2):
        if R % c == 0 and R // c >= 256:
            return torch.bmm(g.view(c, R // c, -1).transpose(1, 2), x.view(c, R // c, -1)).sum(0)
    return g.t() @ x


def slot_input(obs, start):
    """(B*M, 17) per-slot input as ObstacleEncoder.forward builds it, plus a column of ones that carries the first layer's
    bias through the GEMM (addmm is several times slower than mm on MPS), and (B, M) flags."""
    s, f = start, 10
    ob, on = obs[:, s:s + M * f].reshape(-1, M, f), obs[:, s + M * f:s + M * f + M]
    gate = obs[:, 38:50].reshape(-1, 4, 3).mean(1)
    ctx = torch.cat([obs[:, 3:6], gate], 1)[:, None].expand(-1, M, -1)
    return torch.cat([ob, ctx, torch.ones_like(ctx[..., :1])], -1).reshape(-1, f + 7), on.contiguous()


class _Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, on, W1a, b1a, W2a, b2a, Woa, boa, W1c, b1c, W2c, b2c, Woc, boc):
        R, B = x.shape[0], on.shape[0]
        W1 = torch.cat([torch.cat([W1a, W1c]), torch.cat([b1a, b1c])[:, None]], 1)   # (2W, 17), bias last
        z1 = x @ W1.t()                                                   # (R, 2W)
        h1 = F.elu(z1)
        W2 = torch.stack([W2a, W2c])                                      # (2, W, W)
        z2 = torch.baddbmm(torch.stack([b2a, b2c])[:, None], h1.view(R, 2, W).transpose(0, 1), W2.transpose(1, 2))  # (2, R, W)
        z2 = z2.transpose(0, 1).reshape(R, 2 * W)
        pool = torch.empty(B, 2, 2 * W, device=x.device)
        _lib().pool_fwd(pool, z2, on, B * 2 * W, threads=B * 2 * W)
        ya = torch.addmm(boa, pool[:, 0], Woa.t())
        yc = torch.addmm(boc, pool[:, 1], Woc.t())
        ctx.save_for_backward(x, on, z1, h1, z2, pool, W2, Woa, Woc)
        return ya, yc

    @staticmethod
    def backward(ctx, gya, gyc):
        x, on, z1, h1, z2, pool, W2, Woa, Woc = ctx.saved_tensors
        R, B = x.shape[0], on.shape[0]
        gya, gyc = gya.contiguous(), gyc.contiguous()
        gWoa, gWoc = _wgrad(gya, pool[:, 0]), _wgrad(gyc, pool[:, 1])
        gpool = torch.stack([gya @ Woa, gyc @ Woc], 1)                     # (B, 2, 2W)
        gz2 = torch.empty_like(z2)
        _lib().pool_bwd(gz2, z2, on, gpool, B * 2 * W, threads=B * 2 * W)
        gz2g = gz2.view(R, 2, W)
        gW2 = _wgrad(gz2, h1)                    # (2W, 2W): the diagonal blocks are the two groups' (faster than two strided GEMMs)
        gW2a, gW2c = gW2[:W, :W], gW2[W:, W:]
        gb2 = gz2g.sum(0)
        gh1 = torch.bmm(gz2g.transpose(0, 1), W2).transpose(0, 1).reshape(R, 2 * W)
        gz1 = torch.empty_like(z1)
        _lib().elu_bwd(gz1, z1, gh1, gz1.numel(), threads=gz1.numel())
        gW1 = _wgrad(gz1, x)                     # (2W, 17); the last column is the bias gradient
        return (None, None, gW1[:W, :-1], gW1[:W, -1], gW2a, gb2[0], gWoa, gya.sum(0),
                gW1[W:, :-1], gW1[W:, -1], gW2c, gb2[1], gWoc, gyc.sum(0))


def supported(enc_a, enc_c):
    """The fused pair needs default-width encoders reading the same slots of the same leading columns."""
    return (enc_a is not None and enc_c is not None and enc_a.start == enc_c.start and enc_a.net[0].out_features == W
            and enc_a.M == M and enc_c.net[0].out_features == W)


@torch.compiler.disable
def pair(enc_a, enc_c, obs):
    """(enc_a(obs), enc_c(obs)) in one fused pass; obs: the actor input (the critic's input begins with it)."""
    x, on = slot_input(obs, enc_a.start)
    p = []
    for e in (enc_a, enc_c):
        p += [e.net[0].weight, e.net[0].bias, e.net[2].weight, e.net[2].bias, e.out.weight, e.out.bias]
    return _Pair.apply(x, on, *p)
