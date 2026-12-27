"""MemStudent.unroll's recurrence (attention read of the remembered frames + GRU cell, 100 steps) as two Metal kernels for MPS:
one forward kernel and one backward (BPTT) kernel, each a single launch that runs every time step, one threadgroup per sequence and
one thread per hidden unit. PyTorch otherwise launches ~60 small kernels per step forward and backward, at a batch of only 32
sequences per training chunk, so the unroll is launch-bound.

Same equations as MemStudent.unroll / attend / nn.GRUCell (r, z, n gates in PyTorch's order); sums run in a different order, so
results agree to float rounding. The h-independent parts (the GRU input projection of features, flags and counter, the query of
features and vector, the memory tokens) stay in PyTorch; their gradients and the weight gradients of the recurrent matrices come
from batched GEMMs over all steps after the backward kernel.
"""
from __future__ import annotations

import math

import torch

from .metal import library

_SRC = r"""
// Shapes: T steps, B sequences, H hidden (= threads per group), D query/memory width, K1 tokens (null + remembered frames).
// Weights are passed transposed where that makes the per-thread reads coalesced: WhT (H,D), WmT (D,3H), WhhT (H,3H).
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void gru_fwd(device float* hs [[buffer(0)]], device float* sv [[buffer(1)]], device float* aw [[buffer(2)]],
                    constant float* h0 [[buffer(3)]], constant float* keep [[buffer(4)]], constant float* q0 [[buffer(5)]],
                    constant float* WhT [[buffer(6)]], constant float* key [[buffer(7)]], constant float* val [[buffer(8)]],
                    constant float* okf [[buffer(9)]], constant float* gis [[buffer(10)]], constant float* WmT [[buffer(11)]],
                    constant float* WhhT [[buffer(12)]], constant float* bhh [[buffer(13)]], constant int& T [[buffer(14)]],
                    constant int& B [[buffer(15)]], uint b [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    threadgroup float hsh[H], qsh[D], msh[D], lsh[K1];
    float h = h0[b * H + j];
    for (int t = 0; t < T; ++t) {
        const long tb = (long)t * B + b;
        h = h * keep[tb];
        hsh[j] = h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < D) {                                            // query: q0 + Wh h
            float acc = q0[tb * D + j];
            for (int i = 0; i < H; ++i) acc = fma(WhT[i * D + j], hsh[i], acc);
            qsh[j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < K1) {                                           // scores, masked
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc = fma(key[(tb * K1 + j) * D + d], qsh[d], acc);
            lsh[j] = okf[tb * K1 + j] > 0.5f ? acc / SQRTD : -1e4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = lsh[0];
        for (int k = 1; k < K1; ++k) mx = max(mx, lsh[k]);
        float w[K1], den = 0.0f;
        for (int k = 0; k < K1; ++k) { w[k] = exp(lsh[k] - mx); den += w[k]; }
        for (int k = 0; k < K1; ++k) w[k] = w[k] / den;
        if (j < D) {                                            // read-out m = sum_k w_k val_k
            float acc = 0.0f;
            for (int k = 0; k < K1; ++k) acc = fma(w[k], val[(tb * K1 + k) * D + j], acc);
            msh[j] = acc;
            sv[(tb * SV) + 5 * H + j] = qsh[j];
            sv[(tb * SV) + 5 * H + D + j] = acc;
        }
        if (j < K1) aw[tb * K1 + j] = w[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gi[3], gh[3];
        for (int g = 0; g < 3; ++g) { gi[g] = gis[tb * 3 * H + g * H + j]; gh[g] = bhh[g * H + j]; }
        for (int d = 0; d < D; ++d) {
            const float md = msh[d];
            for (int g = 0; g < 3; ++g) gi[g] = fma(WmT[d * 3 * H + g * H + j], md, gi[g]);
        }
        for (int i = 0; i < H; ++i) {
            const float hi = hsh[i];
            for (int g = 0; g < 3; ++g) gh[g] = fma(WhhT[i * 3 * H + g * H + j], hi, gh[g]);
        }
        const float r = sigm(gi[0] + gh[0]), z = sigm(gi[1] + gh[1]);
        const float n = tanh(gi[2] + r * gh[2]);
        const float hn = (1.0f - z) * n + z * h;
        device float* s = sv + tb * SV;                          // saved for backward: h (masked), r, z, n, gh_n
        s[j] = h; s[H + j] = r; s[2 * H + j] = z; s[3 * H + j] = n; s[4 * H + j] = gh[2];
        hs[tb * H + j] = hn;
        h = hn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gru_bwd(device float* dgi [[buffer(0)]], device float* dgh [[buffer(1)]], device float* dq [[buffer(2)]],
                    device float* dkey [[buffer(3)]], device float* dval [[buffer(4)]], device float* dh0 [[buffer(5)]],
                    constant float* dhs [[buffer(6)]], constant float* sv [[buffer(7)]], constant float* aw [[buffer(8)]],
                    constant float* keep [[buffer(9)]], constant float* Wh [[buffer(10)]], constant float* key [[buffer(11)]],
                    constant float* val [[buffer(12)]], constant float* okf [[buffer(13)]], constant float* Wm [[buffer(14)]],
                    constant float* Whh [[buffer(15)]], constant int& T [[buffer(16)]], constant int& B [[buffer(17)]],
                    uint b [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    threadgroup float ghs[3 * H], gis_[3 * H], dms[D], dqs[D], dls[K1], dws[K1];
    float carry = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const long tb = (long)t * B + b;
        constant float* s = sv + tb * SV;
        const float h = s[j], r = s[H + j], z = s[2 * H + j], n = s[3 * H + j], ghn = s[4 * H + j];
        const float dh = dhs[tb * H + j] + carry;
        const float dn = dh * (1.0f - z);
        const float dz = dh * (h - n);
        const float dan = dn * (1.0f - n * n);
        const float dar = dan * ghn * r * (1.0f - r);
        const float daz = dz * z * (1.0f - z);
        const float g0 = dar, g1 = daz, gi2 = dan, gh2 = dan * r;
        gis_[j] = g0; gis_[H + j] = g1; gis_[2 * H + j] = gi2;
        ghs[j] = g0; ghs[H + j] = g1; ghs[2 * H + j] = gh2;
        dgi[tb * 3 * H + j] = g0; dgi[tb * 3 * H + H + j] = g1; dgi[tb * 3 * H + 2 * H + j] = gi2;
        dgh[tb * 3 * H + j] = g0; dgh[tb * 3 * H + H + j] = g1; dgh[tb * 3 * H + 2 * H + j] = gh2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dprev = dh * z;
        for (int row = 0; row < 3 * H; ++row) dprev = fma(Whh[row * H + j], ghs[row], dprev);
        if (j < D) {                                            // dm = Wm^T dgi
            float acc = 0.0f;
            for (int row = 0; row < 3 * H; ++row) acc = fma(Wm[row * D + j], gis_[row], acc);
            dms[j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float w[K1];
        for (int k = 0; k < K1; ++k) w[k] = aw[tb * K1 + k];
        if (j < K1) {                                           // dw_k = dm . val_k
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc = fma(dms[d], val[(tb * K1 + j) * D + d], acc);
            dws[j] = acc;
        }
        if (j < D)
            for (int k = 0; k < K1; ++k) dval[(tb * K1 + k) * D + j] = w[k] * dms[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sw = 0.0f;
        for (int k = 0; k < K1; ++k) sw = fma(w[k], dws[k], sw);
        if (j < K1) dls[j] = okf[tb * K1 + j] > 0.5f ? w[j] * (dws[j] - sw) / SQRTD : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < D) {                                            // dq = sum_k dl_k key_k; dkey_k = dl_k q
            const float qd = s[5 * H + j];
            float acc = 0.0f;
            for (int k = 0; k < K1; ++k) {
                acc = fma(dls[k], key[(tb * K1 + k) * D + j], acc);
                dkey[(tb * K1 + k) * D + j] = dls[k] * qd;
            }
            dqs[j] = acc;
            dq[tb * D + j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int d = 0; d < D; ++d) dprev = fma(Wh[d * H + j], dqs[d], dprev);
        carry = dprev * keep[tb];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dh0[b * H + j] = carry;
}
"""


def _lib(H, D, K1):
    return library(f"fastgru_{H}_{D}_{K1}", f"#define H {H}\n#define D {D}\n#define K1 {K1}\n#define SV {5 * H + 2 * D}\n"
                   f"#define SQRTD {float(math.sqrt(D))!r}f\n" + _SRC)


def supported(H, D, K1):
    return H in (64, 128, 256, 512, 1024) and D <= H and K1 <= min(H, 32)


class Recurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h0, keep, q0, Wh, key, val, okf, gis, Wm, Whh, bhh):
        T, B, D = q0.shape
        H, K1 = h0.shape[1], key.shape[2]
        lib = _lib(H, D, K1)
        hs = torch.empty(T, B, H, device=h0.device)
        sv = torch.empty(T, B, 5 * H + 2 * D, device=h0.device)
        aw = torch.empty(T, B, K1, device=h0.device)
        c = lambda x: x.contiguous()
        lib.gru_fwd(hs, sv, aw, c(h0), c(keep), c(q0), c(Wh.t()), c(key), c(val), c(okf), c(gis), c(Wm.t()), c(Whh.t()), c(bhh),
                    T, B, threads=B * H, group_size=H)
        ctx.save_for_backward(keep, Wh, key, val, okf, Wm, Whh, sv, aw)
        return hs

    @staticmethod
    def backward(ctx, dhs):
        keep, Wh, key, val, okf, Wm, Whh, sv, aw = ctx.saved_tensors
        T, B, K1, D = key.shape
        H = Whh.shape[1]
        lib = _lib(H, D, K1)
        dev = dhs.device
        dgi, dgh = torch.empty(T, B, 3 * H, device=dev), torch.empty(T, B, 3 * H, device=dev)
        dq, dkey, dval = torch.empty(T, B, D, device=dev), torch.empty_like(key), torch.empty_like(val)
        dh0 = torch.empty(B, H, device=dev)
        c = lambda x: x.contiguous()
        lib.gru_bwd(dgi, dgh, dq, dkey, dval, dh0, c(dhs), sv, aw, c(keep), c(Wh), c(key), c(val), c(okf), c(Wm), c(Whh), T, B,
                    threads=B * H, group_size=H)
        hin = sv[..., :H].reshape(T * B, H)
        m = sv[..., 5 * H + D:].reshape(T * B, D)
        dgh2, dgi2, dq2 = dgh.reshape(T * B, 3 * H), dgi.reshape(T * B, 3 * H), dq.reshape(T * B, D)
        return (dh0, None, dq, dq2.t() @ hin, dkey, dval, None, dgi, dgi2.t() @ m, dgh2.t() @ hin, dgh2.sum(0))


def run(h0, keep, q0, Wh, key, val, ok, gis, Wm, Whh, bhh):
    """hs (T,B,H) of the recurrence; keep (T,B) float (0 where the GRU state resets), ok (T,B,K1) bool."""
    return Recurrence.apply(h0, keep, q0, Wh, key, val, ok.float(), gis, Wm, Whh, bhh)
