"""Custom Metal kernels for Apple GPUs (torch.mps.compile_shader), with the pure-PyTorch code as the reference and fallback.

A fused kernel is used only where all of these hold, so CPU and CUDA always run the original PyTorch code:
  * the tensors live on an MPS device and this torch build has torch.mps.compile_shader;
  * the environment variable DRONERL_FUSED is not "0" (DRONERL_FUSED=0 forces the original code everywhere, e.g. to compare).

Every kernel is compiled with `fp math_mode(safe)` and `fp contract(off)`: no fast-math approximations and no fused
multiply-adds the PyTorch ops would not do, so elementwise arithmetic matches the MPS PyTorch path bit for bit where the
operation order is the same; transcendental functions (exp, sqrt, rsqrt, ...) may differ by an ulp. Tests compare each kernel
with its PyTorch reference (tests/test_fused.py).
"""
from __future__ import annotations

import os

import torch

HEADER = """#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
"""

_LIBS: dict[str, object] = {}


def available() -> bool:
    return hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader") and torch.backends.mps.is_available()


def use_fused(device) -> bool:
    """True when the fused Metal path should be used for tensors on `device`."""
    return torch.device(device).type == "mps" and os.environ.get("DRONERL_FUSED", "1") != "0" and available()


def library(name: str, source: str):
    """Compile `source` (HEADER prepended) once per process and return the library; its kernels are attributes."""
    lib = _LIBS.get(name)
    if lib is None:
        lib = _LIBS[name] = torch.mps.compile_shader(HEADER + source)
    return lib


def use_compile(device) -> bool:
    """torch.compile for the environment's per-step tensor code (RaceEnv.observe, Course/Track.check, the reward): opt-in with
    DRONERL_COMPILE=1 (scripts/train.py --compile sets it), on MPS (with the fused kernels) or CUDA (inductor/Triton, not yet
    tested on a real CUDA machine; a graph that fails to compile runs eagerly), never on the CPU or with DRONERL_FUSED=0."""
    if os.environ.get("DRONERL_COMPILE", "0") != "1" or os.environ.get("DRONERL_FUSED", "1") == "0":
        return False
    return torch.device(device).type == "cuda" or use_fused(device)


def compiled(fn, device):
    """torch.compile(fn) when use_compile(device), else fn unchanged. Shapes are static per env size (the training env and the
    evaluation env each get their own graphs)."""
    if not use_compile(device):
        return fn
    import torch._dynamo
    import torch._inductor.config as ic
    ic.max_fusion_unique_io_buffers = 24     # Metal kernels take at most 31 buffers; inductor's fused kernels can exceed that
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.suppress_errors = True  # a graph inductor fails to compile runs eagerly (seen: Track.check on moving courses)
    return torch.compile(fn, dynamic=False)


_CDIST_MIN_SRC = """
// out[b, i, j] = min over rows m of block i (gx rows) and columns k of block j (gy columns) of torch.cdist(x, y)[b, m, k], with
// cdist's matrix-multiply formula (used for more than 25 rows or columns) in the order it evaluates it:
// sqrt(max(fma(1, |y|^2, fma(|x|^2, 1, fma(-2 x1, y1, (-2 x0) y0))), 0)), |v|^2 = v0^2 + v1^2.
kernel void cdist_min(device float* out [[buffer(0)]], constant float2* x [[buffer(1)]], constant float2* y [[buffer(2)]],
                      constant int* dims [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    const int M = dims[0], K = dims[1], gx = dims[2], gy = dims[3], total = dims[4];
    if ((int)t >= total) return;
    const int I = M / gx, J = K / gy;
    const int j = t % J, i = (t / J) % I, b = t / (I * J);
    float best = INFINITY;
    for (int m = i * gx; m < (i + 1) * gx; ++m) {
        const float2 p = x[b * M + m];
        const float xn = p.x * p.x + p.y * p.y, ax = -2.0f * p.x, ay = -2.0f * p.y;
        for (int k = j * gy; k < (j + 1) * gy; ++k) {
            const float2 q = y[b * K + k];
            const float yn = q.x * q.x + q.y * q.y;
            float acc = fma(ay, q.y, ax * q.x);
            acc = fma(xn, 1.0f, acc);
            acc = fma(1.0f, yn, acc);
            best = min(best, sqrt(max(acc, 0.0f)));
        }
    }
    out[t] = best;
}
"""


def cdist_min(x, y, gx, gy):
    """torch.cdist(x, y) (B,M,K) for points in the plane (x (B,M,2), y (B,K,2), M or K > 25), reduced by the minimum over blocks of
    gx consecutive rows and gy consecutive columns: (B, M // gx, K // gy). One Metal kernel, bit-identical to torch.cdist's values,
    without the (B,M,K) matrix; use it only where use_fused(x.device)."""
    B, M, _ = x.shape
    K = y.shape[1]
    assert M % gx == 0 and K % gy == 0 and (M > 25 or K > 25)
    out = torch.empty(B, M // gx, K // gy, device=x.device, dtype=torch.float32)
    dims = torch.tensor([M, K, gx, gy, out.numel()], dtype=torch.int32, device=x.device)
    library("cdist_min", _CDIST_MIN_SRC).cdist_min(out, x.contiguous(), y.contiguous(), dims, threads=out.numel())
    return out


_MASKED_MIN_SRC = """
// out[b] = min over i, j with a[b, i] and c[b, j] of torch.cdist(x, x)[b, i, j] (matrix-multiply formula, as cdist_min, in
// D dimensions), 1e9 where no pair qualifies. One 256-thread group per b.
kernel void masked_min(device float* out [[buffer(0)]], constant float* x [[buffer(1)]], constant bool* a [[buffer(2)]],
                       constant bool* c [[buffer(3)]], constant int& K [[buffer(4)]], uint b [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[256];
    float best = 1e9f;
    constant float* xb = x + (long)b * K * D;
    for (int w = tid; w < K * K; w += 256) {
        const int i = w / K, j = w % K;
        if (!a[(long)b * K + i] || !c[(long)b * K + j]) continue;
        float xn = xb[i * D] * xb[i * D], yn = xb[j * D] * xb[j * D];
        float acc = (-2.0f * xb[i * D]) * xb[j * D];
        for (int e = 1; e < D; ++e) {
            xn = xn + xb[i * D + e] * xb[i * D + e];
            yn = yn + xb[j * D + e] * xb[j * D + e];
            acc = fma(-2.0f * xb[i * D + e], xb[j * D + e], acc);
        }
        acc = fma(xn, 1.0f, acc);
        acc = fma(1.0f, yn, acc);
        best = min(best, sqrt(max(acc, 0.0f)));
    }
    red[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)tid < s) red[tid] = min(red[tid], red[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[b] = red[0];
}
"""


def masked_self_min(x, a, c):
    """torch.where(a[:, :, None] & c[:, None, :], torch.cdist(x, x), 1e9).amin((1, 2)) for x (B,K,D) with K > 25, a and c
    (B,K) bool, as one Metal kernel without the (B,K,K) matrix; bit-identical. Use only where use_fused(x.device)."""
    B, K, D = x.shape
    assert K > 25
    out = torch.empty(B, device=x.device)
    library(f"masked_min{D}", f"#define D {D}\n" + _MASKED_MIN_SRC).masked_min(
        out, x.contiguous(), a.contiguous(), c.contiguous(), K, threads=B * 256, group_size=256)
    return out
