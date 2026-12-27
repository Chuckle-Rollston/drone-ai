"""render._trace as one Metal kernel (one thread per traced ray), for the student camera on MPS.

The kernel is a line-by-line port of render._trace: the same primitives, the same operations in the same order, compiled
without fast math or contracted multiply-adds (metal.HEADER), so images equal the PyTorch renderer's up to float rounding
(transcendentals and the compiled reference's own reassociation can move a value by an ulp, which flips a pixel only exactly at
an object edge or a uint8 rounding boundary). Unlike the fused torch.compile kernel it shades a primitive only where it is
the nearest hit so far, and it never materialises per-primitive intermediates.

Supported: everything the student camera uses (two-gate and long courses, tilted gates, numbered gates with stacked-sign
placement, LED strips, per-env FOV and appearance) and the chase-view drone with its ground shadow. Only the rainbow `marks`
signs fall back to the PyTorch renderer (Renderer.render checks `supported`).

Per-env inputs come in render._pack's packed buffer; the layout (names, offsets, shapes) and the course geometry are compiled
into the kernel as constants, one library per distinct layout.
"""
from __future__ import annotations

import math

import torch

from .metal import library
from .render import DIGIT_GAP, DIGIT_H, DIGIT_T, DIGIT_W, FAR, NEAR, SIGN_HALF

_SRC = r"""
inline float inv_(float d) { return 1.0f / (fabs(d) < 1e-7f ? 1e-7f : d); }
inline float sgn_(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }
inline float clamp01(float x) { return min(max(x, 0.0f), 1.0f); }

#if NUMBERS
inline bool seg7(float d, float u, float w) {
    const float H = DH, W = DW, T = DT;
    const bool au = fabs(u) < W;
    const bool h_top = au && fabs(w - HMT) < T, h_bot = au && fabs(w - MHPT) < T, h_mid = au && fabs(w - 0.0f) < T;
    const bool up = (w >= 0.0f) && (w < H), lo = (w < 0.0f) && (w > -H);
    const bool vr = fabs(u - WMT) < T, vl = fabs(u - MWMT) < T;
    bool out = false;
    out = out || (h_top && d != 1.0f && d != 4.0f);
    out = out || (vr && up && d != 5.0f && d != 6.0f);
    out = out || (vr && lo && d != 2.0f);
    out = out || (h_bot && d != 1.0f && d != 4.0f && d != 7.0f);
    out = out || (vl && lo && (d == 0.0f || d == 2.0f || d == 6.0f || d == 8.0f));
    out = out || (vl && up && d != 1.0f && d != 2.0f && d != 3.0f && d != 7.0f);
    out = out || (h_mid && d != 0.0f && d != 1.0f && d != 7.0f);
    return out;
}
inline bool number_mask(float num, float u, float w) {
    const float tens = floor(num / 10.0f);
    const float units = num - 10.0f * tens;
    if (tens > 0.0f) return seg7(tens, u + GAP, w) || seg7(units, u - GAP, w);
    return seg7(units, u, w);
}
#endif

#define A(name, i) pk[O_##name + (i)]

kernel void trace(device float* rgb [[buffer(0)]], device float* depth [[buffer(1)]], constant float* packed [[buffer(2)]],
                  constant float* uu [[buffer(3)]], constant float* vv [[buffer(4)]], constant float& pix0 [[buffer(5)]],
                  constant int& total [[buffer(6)]], uint t_ [[thread_position_in_grid]]) {
    if ((int)t_ >= total) return;
    const int n = t_ / (IH * IW), px_ = t_ % IW, py_ = (t_ / IW) % IH;
    constant float* pk = packed + (long)n * PSTRIDE;
    float u = uu[px_], v = vv[py_], pix = pix0;
#if HAS_fov
    { const float k = A(fov, 0); u = u * k; v = v * k; pix = pix * k; }
#endif
    const float qw = A(cam_quat, 0), qx = A(cam_quat, 1), qy = A(cam_quat, 2), qz = A(cam_quat, 3);
    const float f0 = 1.0f - 2.0f * (qy * qy + qz * qz), f1 = 2.0f * (qx * qy + qw * qz), f2 = 2.0f * (qx * qz - qw * qy);
    const float l0 = 2.0f * (qx * qy - qw * qz), l1 = 1.0f - 2.0f * (qx * qx + qz * qz), l2 = 2.0f * (qy * qz + qw * qx);
    const float u0 = 2.0f * (qx * qz + qw * qy), u1 = 2.0f * (qy * qz - qw * qx), u2 = 1.0f - 2.0f * (qx * qx + qy * qy);
    const float o[3] = {A(cam_pos, 0), A(cam_pos, 1), A(cam_pos, 2)};
    float d[3] = {f0 + l0 * u + u0 * v, f1 + l1 * u + u1 * v, f2 + l2 * u + u2 * v};
    for (int k = 0; k < 3; ++k) d[k] = fabs(d[k]) < 1e-7f ? 1e-7f : d[k];
    const float L[3] = {A(light, 0), A(light, 1), A(light, 2)};
    const float amb = A(ambient, 0), tex = A(tex, 0);
#define SHADE(lam) (amb + (1.0f - amb) * max((lam), 0.0f))
    // sky
    const float hor[3] = {A(horizon, 0), A(horizon, 1), A(horizon, 2)};
    const float inv_len = rsqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float wsky = clamp01(d[2] * inv_len * 1.6f);
    float col[3];
    for (int k = 0; k < 3; ++k) col[k] = hor[k] + (A(zenith, k) - hor[k]) * wsky;
    float best = FARV;
    // ground
    const float inv_z = inv_(d[2]);
    {
        const float t = -o[2] * inv_z;
        const float x = o[0] + t * d[0], y = o[1] + t * d[1];
        if ((d[2] < 0.0f) && (t > NEARV) && (t < best)) {
            const float foot = t * t * pix / max(fabs(o[2]), 0.05f);
            float c1, c2;
            { const float cell = tex; const float s = floor(x / cell) + floor(y / cell);
              c1 = (s - 2.0f * floor(s * 0.5f) - 0.5f) * clamp01(1.0f - foot / cell); }
            { const float cell = tex * 0.25f; const float s = floor(x / cell) + floor(y / cell);
              c2 = (s - 2.0f * floor(s * 0.5f) - 0.5f) * clamp01(1.0f - foot / cell); }
            const float w = 0.5f + 0.75f * c1 + 0.25f * c2;
            const bool inside = (x > LO0) && (x < HI0) && (y > LO1) && (y < HI1);
            float s = SHADE(L[2]) * (inside ? 1.0f : 0.7f);
#if HAS_drone_pos
            {   // soft contact shadow straight below the drone
                const float ddx = x - A(drone_pos, 0), ddy = y - A(drone_pos, 1);
                const float r2 = ddx * ddx + ddy * ddy;
                s = s * (1.0f - 0.65f * clamp01((0.24f - sqrt(r2)) * 12.0f));
            }
#endif
            for (int k = 0; k < 3; ++k) { const float ga = A(ground_a, k); col[k] = (ga + (A(ground_b, k) - ga) * w) * s; }
            best = t;
        }
    }
    // arena walls
    {
        const float ix = inv_(d[0]), iy = inv_(d[1]);
        const float px = d[0] > 0.0f ? HI0 : LO0, py = d[1] > 0.0f ? HI1 : LO1;
        const float qx2 = d[0] > 0.0f ? LO0 : HI0, qy2 = d[1] > 0.0f ? LO1 : HI1;
        const float tx = (px - o[0]) * ix, ty = (py - o[1]) * iy;
        const float t = min(tx, ty);
        const float enter = max((qx2 - o[0]) * ix, (qy2 - o[1]) * iy);
        const float z = o[2] + t * d[2];
        if ((t > enter) && (t > NEARV) && (z >= 0.0f) && (z <= HI2) && (t < best)) {
            const float along = tx < ty ? o[1] + t * d[1] : o[0] + t * d[0];
            const float cell = 2.0f * tex;
            float chk = floor(along / cell) + floor(z / cell);
            chk = (chk - 2.0f * floor(chk * 0.5f) - 0.5f) * clamp01(1.0f - t * pix / cell * 2.0f);
            const float lam = tx < ty ? -sgn_(d[0]) * L[0] : -sgn_(d[1]) * L[1];
            const float s = SHADE(lam) * (1.0f + 0.28f * chk) * (z > HI2M ? 0.6f : 1.0f);
            for (int k = 0; k < 3; ++k) col[k] = A(wall, k) * s;
            best = t;
        }
    }
    // vertical capped cylinders
    {
        const float a = d[0] * d[0] + d[1] * d[1];
        const float inv_a = 1.0f / max(a, 1e-9f);
        for (int i = 0; i < NCYL; ++i) {
            if (!(A(cyl_on, i) > 0.5f)) continue;
            const float ox = o[0] - A(cyl_xy, 2 * i), oy = o[1] - A(cyl_xy, 2 * i + 1), r = A(cyl_r, i), h = A(cyl_h, i);
            const float b = ox * d[0] + oy * d[1];
            const float disc = b * b - a * (ox * ox + oy * oy - r * r);
            const float ts = (-b - sqrt(max(disc, 0.0f))) * inv_a;
            const float z = o[2] + ts * d[2];
            const bool side = (disc > 0.0f) && (z >= 0.0f) && (z <= h) && (ts > NEARV);
            const float tc = (h - o[2]) * inv_z;
            const float cx = ox + tc * d[0], cy = oy + tc * d[1];
            const bool cap = (o[2] > h) && (tc > NEARV) && (cx * cx + cy * cy <= r * r);
            const float t = cap ? tc : ts;
            if ((side || cap) && (t < best)) {
                float s;
                if (cap) s = SHADE(L[2]);
                else {
                    const float lam = ((ox + ts * d[0]) * L[0] + (oy + ts * d[1]) * L[1]) / r;
                    const float band = floor(z / (0.5f * tex));
                    s = SHADE(lam) * (0.78f + 0.22f * (band - 2.0f * floor(band * 0.5f)));
                }
                for (int k = 0; k < 3; ++k) col[k] = A(cyl, (i % KCYL) * 3 + k) * s;
                best = t;
            }
        }
    }
    // yawed boxes
    for (int i = 0; i < NBOX; ++i) {
        if (!(A(box_on, i) > 0.5f)) continue;
        const float c = cos(A(box_yaw, i)), s_ = sin(A(box_yaw, i));
        const float p0 = o[0] - A(box_pos, 3 * i), p1 = o[1] - A(box_pos, 3 * i + 1), p2 = o[2] - A(box_pos, 3 * i + 2);
        const float ob[3] = {c * p0 + s_ * p1, c * p1 - s_ * p0, p2};
        const float db[3] = {c * d[0] + s_ * d[1], c * d[1] - s_ * d[0], d[2]};
        const float lb[3] = {c * L[0] + s_ * L[1], c * L[1] - s_ * L[0], L[2]};
        float nr[3], fr[3], ndl[3];
        for (int k = 0; k < 3; ++k) {
            const float iv = inv_(db[k]);
            const float cc = -ob[k] * iv, rr = A(box_half, 3 * i + k) * fabs(iv);
            nr[k] = cc - rr; fr[k] = cc + rr; ndl[k] = -sgn_(db[k]) * lb[k];
        }
        const float t0 = max(max(nr[0], nr[1]), nr[2]);
        const float t1 = min(min(fr[0], fr[1]), fr[2]);
        if ((t0 < t1) && (t0 > NEARV) && (t0 < best)) {
            const float lam = t0 == nr[0] ? ndl[0] : (t0 == nr[1] ? ndl[1] : ndl[2]);
            const float s = SHADE(lam);
            for (int k = 0; k < 3; ++k) col[k] = A(box, (i % KBOX) * 3 + k) * s;
            best = t0;
        }
    }
    // gates: outer box minus square tunnel
    for (int i = 0; i < NGATE; ++i) {
        const float cy_ = cos(A(gate_yaw, i)), sy_ = sin(A(gate_yaw, i));
        const float rel[3] = {o[0] - A(gate_pos, 3 * i), o[1] - A(gate_pos, 3 * i + 1), o[2] - A(gate_pos, 3 * i + 2)};
        float og[3], dg[3], lg[3];
#if HAS_gate_pitch
        const float cp = cos(A(gate_pitch, i)), sp = sin(A(gate_pitch, i)), cr = cos(A(gate_roll, i)), sr = sin(A(gate_roll, i));
#define ROT(P, OUT) { const float x_ = P[0] * cy_ + P[1] * sy_, y_ = P[1] * cy_ - P[0] * sy_; \
                      const float x2 = x_ * cp + P[2] * sp, z_ = P[2] * cp - x_ * sp; \
                      OUT[0] = x2; OUT[1] = y_ * cr + z_ * sr; OUT[2] = z_ * cr - y_ * sr; }
#else
#define ROT(P, OUT) { OUT[0] = cy_ * P[0] + sy_ * P[1]; OUT[1] = cy_ * P[1] - sy_ * P[0]; OUT[2] = P[2]; }
#endif
        ROT(rel, og); ROT(d, dg); ROT(L, lg);
#undef ROT
        float c[3], r[3];
        for (int k = 0; k < 3; ++k) { const float iv = inv_(dg[k]); c[k] = -og[k] * iv; r[k] = fabs(iv); }
        const float fx = c[0] - HDEPTH * r[0];
        const float t0 = max(fx, max(c[1] - HOUT * r[1], c[2] - HOUT * r[2]));
        const float t1 = min(c[0] + HDEPTH * r[0], min(c[1] + HOUT * r[1], c[2] + HOUT * r[2]));
        const float ey = c[1] + HIN * r[1], ez = c[2] + HIN * r[2];
        const float s0 = max(c[1] - HIN * r[1], c[2] - HIN * r[2]);
        const float s1 = min(ey, ez);
        const float start = max(t0, NEARV);
        const bool in_tunnel = (s0 < start) && (start < s1);
        float t = in_tunnel ? s1 : t0;
        bool ok = (t0 < t1) && (t < t1) && (t > NEARV);
#if NUMBERS
        float sy = og[1] + fx * dg[1], sz = og[2] + fx * dg[2] - HOUT - SH;
#if HAS_sign_side
        { const float sd = A(sign_side, i);
          if (sd != 0.0f) { sy = og[1] + fx * dg[1] - sd * HOUTSH; sz = og[2] + fx * dg[2]; } }
#endif
        const bool sign = (max(fabs(sy), fabs(sz)) < SH) && (fx > NEARV);
        const bool hit = (ok || sign) && ((sign ? fx : t) < best);
#else
        const bool hit = ok && (t < best);
#endif
        if (!hit) continue;
        const bool on_x = !in_tunnel && (t0 == fx);
        const bool on_y = in_tunnel ? (ey < ez) : (t0 == c[1] - HOUT * r[1]);
        float sg[3];
        for (int k = 0; k < 3; ++k) sg[k] = -sgn_(dg[k]) * lg[k];
        const float lam = on_x ? sg[0] : (on_y ? sg[1] : sg[2]);
        const float hy = og[1] + t * dg[1], hz = og[2] + t * dg[2];
        const bool rim = max(fabs(hy), fabs(hz)) < RIM;
        float hatch = floor((hy + hz) * 5.0f);
        hatch = (hatch - 2.0f * floor(hatch * 0.5f)) * 0.45f + 0.12f;
        float base[3];
#if NUMBERS
#if HAS_gate_num
        const float num = A(gate_num, i);
#else
        const float num = (float)(i + 1);
#endif
        {
            const float x_ = num - 1.0f;
            const float ci = x_ - 7.0f * floor(x_ / 7.0f);
            for (int k = 0; k < 3; ++k) {
                float acc = 0.0f;
                for (int j = 0; j < 7; ++j) acc = acc + (ci == (float)j ? A(gate, j * 3 + k) : 0.0f);
                base[k] = acc;
            }
        }
#elif HAS_gate_last
        { const float kl = A(gate_last, i);
          for (int k = 0; k < 3; ++k) base[k] = A(gate, k) * (1.0f - kl) + A(gate, 3 + k) * kl; }
#else
        for (int k = 0; k < 3; ++k) base[k] = A(gate, i * 3 + k);
#endif
        float front[3];
        for (int k = 0; k < 3; ++k) front[k] = rim ? 0.95f : base[k];
#if HAS_gate_glow
        const float g = A(gate_glow, i);
        {
            const float per = fabs(hy) >= fabs(hz) ? hz : hy;
            const float fl = floor(per * 5.0f);
            const bool dash = ((fl - 2.0f * floor(fl / 2.0f)) < 1.0f) && !rim && (max(fabs(hy), fabs(hz)) > LEDR) && (g >= 0.0f);
            if (dash) {
                for (int k = 0; k < 3; ++k) {
#if HAS_led_rgb
                    const float b = A(led_rgb, k);
#else
                    const float b = base[k];
#endif
                    front[k] = (0.35f + 0.65f * g) * (0.45f + 0.55f * b) + 0.5f * g * (1.0f - b);
                }
            }
        }
#endif
        const bool is_back = on_x && (dg[0] < 0.0f);
        float s = 0.55f + 0.45f * SHADE(lam);
#if HAS_gate_glow
        s = max(s, g);
#endif
        float face[3];
        for (int k = 0; k < 3; ++k) face[k] = s * (is_back ? base[k] * hatch : (on_x ? front[k] : base[k] * 0.7f));
#if NUMBERS
        if (sign) {
            const bool sym = number_mask(num, -sy, sz);
            const float s2 = 0.55f + 0.45f * SHADE(sg[0]);
            const bool back = dg[0] < 0.0f;
            for (int k = 0; k < 3; ++k) face[k] = s2 * (back ? 0.2f * base[k] : (sym ? 0.03f : base[k]));
            t = fx;
        }
#endif
        for (int k = 0; k < 3; ++k) col[k] = face[k];
        best = t;
    }
#if HAS_drone_pos
    // drone: X of two arms, body, nose and four rotor discs (front pair green, rear pair red)
    {
        const float w = A(drone_quat, 0), x = A(drone_quat, 1), y = A(drone_quat, 2), z = A(drone_quat, 3);
        const float ax[3][3] = {{1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y)},
                                {2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x)},
                                {2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y)}};
        const float rel[3] = {o[0] - A(drone_pos, 0), o[1] - A(drone_pos, 1), o[2] - A(drone_pos, 2)};
        float ob[3], db[3], lb[3];
        for (int k = 0; k < 3; ++k) {
            ob[k] = rel[0] * ax[k][0] + rel[1] * ax[k][1] + rel[2] * ax[k][2];
            db[k] = d[0] * ax[k][0] + d[1] * ax[k][1] + d[2] * ax[k][2];
            lb[k] = L[0] * ax[k][0] + L[1] * ax[k][1] + L[2] * ax[k][2];
        }
        const float q = SQH;
        const float oa[3] = {q * (ob[0] + ob[1]), q * (ob[1] - ob[0]), ob[2]};
        const float da[3] = {q * (db[0] + db[1]), q * (db[1] - db[0]), db[2]};
        const float la[3] = {q * (lb[0] + lb[1]), q * (lb[1] - lb[0]), lb[2]};
        const float ob2[3] = {ob[0] - 0.0f, ob[1], ob[2] - 0.012f};
        const float ob3[3] = {ob[0] - 0.065f, ob[1], ob[2] - 0.012f};
        const float HALF[4][3] = {{0.125f, 0.012f, 0.008f}, {0.012f, 0.125f, 0.008f}, {0.055f, 0.03f, 0.022f}, {0.014f, 0.014f, 0.014f}};
        const float CC[4][3] = {{0.16f, 0.16f, 0.18f}, {0.16f, 0.16f, 0.18f}, {0.92f, 0.92f, 0.95f}, {1.0f, 0.85f, 0.1f}};
        for (int part = 0; part < 4; ++part) {
            thread const float* op = part < 2 ? oa : (part == 2 ? ob2 : ob3);
            thread const float* dp = part < 2 ? da : db;
            thread const float* lp = part < 2 ? la : lb;
            float nr[3], fr[3], ndl[3];
            for (int k = 0; k < 3; ++k) {
                const float iv = inv_(dp[k]);
                const float cc = -op[k] * iv, rr = HALF[part][k] * fabs(iv);
                nr[k] = cc - rr; fr[k] = cc + rr; ndl[k] = -sgn_(dp[k]) * lp[k];
            }
            const float t0 = max(max(nr[0], nr[1]), nr[2]);
            const float t1 = min(min(fr[0], fr[1]), fr[2]);
            if ((t0 < t1) && (t0 > NEARV) && (t0 < best)) {
                const float lam = t0 == nr[0] ? ndl[0] : (t0 == nr[1] ? ndl[1] : ndl[2]);
                const float s = SHADE(lam);
                for (int k = 0; k < 3; ++k) col[k] = CC[part][k] * s;
                best = t0;
            }
        }
        const float t = (0.02f - oa[2]) * inv_(da[2]);
        const float hx = oa[0] + t * da[0], hy = oa[1] + t * da[1];
        const float ax_ = fabs(hx) - 0.125f, ay_ = fabs(hy) - 0.125f;
        const float near2 = min(ax_ * ax_ + hy * hy, ay_ * ay_ + hx * hx);
        if ((near2 < ROTR2) && (t > NEARV) && (t < best)) {
            const bool front = (hx - hy) > 0.0f;
            col[0] = front ? 0.15f : 0.95f; col[1] = front ? 0.95f : 0.15f; col[2] = front ? 0.35f : 0.15f;
            best = t;
        }
    }
#endif
    // haze, exposure
    const float haze = best < FARV ? 1.0f - exp(-best * A(haze, 0)) : 0.0f;
    const float gain = A(gain, 0);
    for (int k = 0; k < 3; ++k) rgb[(long)t_ * 3 + k] = clamp01((col[k] + (hor[k] - col[k]) * haze) * gain);
    depth[t_] = best;
}
"""


def _f(x):
    """float literal for Metal, rounded to float32 as PyTorch rounds a Python scalar."""
    s = f"{float(torch.tensor(float(x), dtype=torch.float32)):.9g}"
    return s + ("f" if any(c in s for c in ".e") else ".0f")


def supported(layout, geom):
    names = {name for name, *_ in layout}
    return not geom[5]                                     # marks (rainbow signs): PyTorch path


def trace(packed, layout, u, v, pix, geom):
    """Same contract as render._trace: rgb (N,H,W,3) in [0,1] and depth (N,H,W)."""
    h_in, border, depth, lo, hi, marks, numbers = geom
    n, H, W = packed.shape[0], v.shape[1], u.shape[2]
    off = {name: (k, shape) for name, k, size, shape in layout}
    defs = {"IH": H, "IW": W, "PSTRIDE": packed.shape[1], "NCYL": off["cyl_r"][1][0], "NBOX": off["box_yaw"][1][0],
            "NGATE": off["gate_yaw"][1][0], "KCYL": off["cyl"][1][0], "KBOX": off["box"][1][0], "NUMBERS": int(bool(numbers))}
    defs.update({f"O_{name}": k for name, (k, _) in off.items()})
    defs.update({f"HAS_{name}": int(name in off) for name in ("fov", "gate_pitch", "gate_num", "gate_last", "gate_glow", "led_rgb",
                                                                  "sign_side", "drone_pos")})
    h_out = h_in + border
    fl = dict(NEARV=NEAR, FARV=FAR, LO0=lo[0], LO1=lo[1], HI0=hi[0], HI1=hi[1], HI2=hi[2], HI2M=hi[2] - 0.15, HDEPTH=0.5 * depth,
              HOUT=h_out, HIN=h_in, RIM=h_in + 0.22 * border, LEDR=h_in + 0.4 * border, SH=SIGN_HALF, HOUTSH=h_out + SIGN_HALF,
              DH=DIGIT_H / 2, DW=DIGIT_W / 2, DT=DIGIT_T / 2, HMT=DIGIT_H / 2 - DIGIT_T / 2, MHPT=-DIGIT_H / 2 + DIGIT_T / 2,
              WMT=DIGIT_W / 2 - DIGIT_T / 2, MWMT=-(DIGIT_W / 2 - DIGIT_T / 2), GAP=DIGIT_GAP,
              SQH=math.sqrt(0.5), ROTR2=0.062 ** 2)
    src = "".join(f"#define {k} {v}\n" for k, v in defs.items()) + "".join(f"#define {k} {_f(v)}\n" for k, v in fl.items()) + _SRC
    lib = library("render_" + str(abs(hash(src))), src)
    rgb = torch.empty(n, H, W, 3, device=packed.device)
    dep = torch.empty(n, H, W, device=packed.device)
    total = n * H * W
    lib.trace(rgb, dep, packed.contiguous(), u.reshape(-1).contiguous(), v.reshape(-1).contiguous(), float(pix), total, threads=total)
    return rgb, dep
