"""Analytical batched ray-caster for the racing course, in plain PyTorch.

Every ray direction is d = x_cam + u*y_cam + v*z_cam with a unit component along the optical axis, so the ray
parameter t IS the metric depth along that axis. Each primitive is intersected in its own frame (slab method): yaw only for
boxes and upright gates, yaw, pitch and roll for tilted gates (course.to_gate; only when the course config has tilted gates),
the nearest hit wins. Env-level quantities have shape (N,1,1) and broadcast against the (1,H,W) pixel grid.

A gate is four bars, but they share one frame, so it is traced as (outer box) minus (square tunnel). That is exactly
the union of the four bars and costs 5 slabs instead of 12.

The kernel is one long chain of elementwise ops. Run eagerly, each op streams the full ray buffer through memory;
for big batches it is therefore passed through torch.compile, which fuses the chain into a few GPU kernels.
The eager and compiled paths run the same code.
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

from .course import to_gate
from .mathutils import quat_mul, quat_rotate

NEAR = 0.02      # m, hits closer than this are ignored
FAR = 100.0      # m, depth reported for sky and the clamp for everything else

GATE_COLORS = ((1.00, 0.42, 0.05), (0.10, 0.45, 1.00))   # gate 1 orange, gate 2 blue
# Marked long courses (TrackCfg.marks): colour i % 7 and symbol i % 4 for gate i, so 28 gates in a row all differ and neighbours
# differ in both. The sign with the symbol stands on top of the frame. It is paint only: nothing collides with it.
RAINBOW = ((0.95, 0.08, 0.06), (1.00, 0.45, 0.00), (1.00, 0.92, 0.10), (0.10, 0.75, 0.20), (0.05, 0.55, 1.00), (0.22, 0.12, 0.72),
           (0.80, 0.25, 0.95))
RAINBOW_NAMES = ("red", "orange", "yellow", "green", "blue", "indigo", "violet")
SYMBOLS = ("plain", "circle", "triangle", "square")
SIGN_HALF = 0.75                 # m
CYL_COLORS = ((0.80, 0.16, 0.20), (0.62, 0.20, 0.62), (0.75, 0.62, 0.14), (0.16, 0.55, 0.40))
BOX_COLORS = ((0.50, 0.33, 0.22), (0.42, 0.42, 0.50))


def gate_style(i, last, marks):
    """(colour, symbol) of gate i, for drawings outside the renderer. The finish is the blue gate, or "finish" (chequered sign)."""
    if not marks:
        return GATE_COLORS[int(last)], "plain"
    return RAINBOW[i % 7], "finish" if last else SYMBOLS[i % 4]


# Numbered gates (CourseCfg.numbers): the sign on top of gate i shows its number i+1 in seven-segment digits. Every gate is the
# same traditional racing orange (owner, 19 Dec 2026: no per-gate rainbow); randomize_appearance varies hue, saturation and
# brightness slightly per gate and per episode (ORANGE_JITTER), so the number, not the shade, says which gate it is.
# The renderer keeps 7 orange variants and gate number k uses variant (k-1) % 7.
ORANGE = (1.00, 0.42, 0.05)
ORANGE_HSV = (0.0649, 0.95, 1.00)
ORANGE_JITTER = (0.035, 0.15, 0.30)  # +- hue, saturation, value at appearance level 1 (level 0.3: about +-4 deg hue, +-9% value)
LED_WARM = (1.00, 0.62, 0.25)       # default LED colour for videos: warm orange-white
DIGIT_H, DIGIT_W, DIGIT_T = 1.10, 0.52, 0.17        # m: digit height, width and bar thickness on the 1.5 m board
DIGIT_GAP = 0.34                                    # m: centre of each digit from the board centre when there are two


def sign_sides(gate_pos, gate_yaw, h_out, S=None):
    """(N,G) float: where each gate's sign stands. 0 = on top of the frame (as always); +-1 = beside it, centred on the frame's
    height, on its +-y side (gate frame, y to the left), used when another gate stands above within the sign's space: centre less
    than 1 m along the gate's axis, higher than this gate's centre but below the sign's top plus that gate's frame
    (dz < 2 h_out + 2 S), and sideways within S + h_out (its frame reaches over the sign). The sign then goes to the side away
    from that gate (+1 if it stands straight above)."""
    S = SIGN_HALF if S is None else S
    rel = gate_pos[:, None, :, :] - gate_pos[:, :, None, :]                                # [n, i, j]: gate j from gate i
    c, s_ = torch.cos(gate_yaw)[:, :, None], torch.sin(gate_yaw)[:, :, None]
    along = rel[..., 0] * c + rel[..., 1] * s_
    lat = rel[..., 1] * c - rel[..., 0] * s_
    dz = rel[..., 2]
    G = gate_pos.shape[1]
    eye = torch.eye(G, dtype=torch.bool, device=gate_pos.device)[None]
    above = (along.abs() < 1.0) & (dz > 0.05) & (dz < 2 * h_out + 2 * S) & (lat.abs() < S + h_out) & ~eye
    lat_near = torch.where(above, lat, torch.where(above.any(-1, keepdim=True), 1e9, 0.0)).abs().argmin(-1, keepdim=True)
    l0 = lat.gather(-1, lat_near)[..., 0]
    side = torch.where(l0 > 0, -1.0, 1.0)
    return torch.where(above.any(-1), side, 0.0)


def _stacked(st) -> bool:
    """Whether any gate of a layout has another gate above it within its sign's space (sign_sides)."""
    return bool((sign_sides(st.gate_pos, st.gate_yaw, 0.96) != 0).any())


def _bars(u, w):
    """The seven bar masks (top, upper right, lower right, bottom, lower left, upper left, middle) at digit-cell coordinates."""
    H, W, T = DIGIT_H / 2, DIGIT_W / 2, DIGIT_T / 2
    au = u.abs() < W
    hor = lambda wc: au & ((w - wc).abs() < T)
    ver = lambda side, upper: ((u - side * (W - T)).abs() < T) & (((w >= 0) & (w < H)) if upper else ((w < 0) & (w > -H)))
    return (hor(H - T), ver(1, True), ver(1, False), hor(-H + T), ver(-1, False), ver(-1, True), hor(0.0))


def _lit(d):
    """Which of the seven bars digit d (tensor of whole numbers 0-9) lights, in _bars order."""
    ne = lambda *ks: torch.stack([d != k for k in ks]).all(0)
    eq = lambda *ks: torch.stack([d == k for k in ks]).any(0)
    return (ne(1, 4), ne(5, 6), d != 2, ne(1, 4, 7), eq(0, 2, 6, 8), ne(1, 2, 3, 7), ne(0, 1, 7))


def _seven_segment(d, u, w):
    """Mask of the lit bars of digit d (tensor of whole numbers 0-9) at digit-cell coordinates u (right), w (up), centred cell."""
    out = None
    for m, lit in zip(_bars(u, w), _lit(d)):
        out = (m & lit) if out is None else out | (m & lit)
    return out


def number_mask(num, u, w):
    """Lit pixels of the number num (1-99) on a sign, u to the reader's right and w up from the board centre."""
    tens = torch.floor(num / 10)
    units = num - 10 * tens
    # two digits: the cells (half width DIGIT_W / 2) lie either side of the centre at +-DIGIT_GAP and do not overlap, so each
    # pixel tests only the digit cell on its own side: one set of bar masks instead of three. Lit flags stay per env.
    two = tens > 0
    left = two & (u < 0)
    uc = torch.where(two, torch.where(left, u + DIGIT_GAP, u - DIGIT_GAP), u)
    out = None
    for m, lu, lt in zip(_bars(uc, w), _lit(units), _lit(tens)):
        x = m & torch.where(left, lt, lu)
        out = x if out is None else out | x
    return out


def hsv_to_rgb(h, s, v):
    """Tensors h (turns), s, v in [0,1] -> (..., 3) rgb."""
    out = []
    for n in (5.0, 3.0, 1.0):
        k = torch.remainder(n + h * 6.0, 6.0)
        out.append(v - v * s * torch.minimum(k, 4.0 - k).clamp(0.0, 1.0))
    return torch.stack(out, -1)


def number_flags(num):
    """Per-gate flags for _number_lit, computed once per frame outside the per-pixel kernel: (..., 15) floats =
    7 lit flags of the units digit, 7 of the tens digit, and 'has two digits'."""
    tens = torch.floor(num / 10)
    units = num - 10 * tens
    return torch.stack(_lit(units) + _lit(tens) + (tens > 0,), -1).float()


def _number_lit(flags, u, w, e):
    """number_mask with the digit logic precomputed by number_flags (flags (N,15); e maps (N,) to (N,1,1))."""
    two = e(flags[:, 14]) > 0.5
    left = two & (u < 0)
    uc = torch.where(two, torch.where(left, u + DIGIT_GAP, u - DIGIT_GAP), u)
    out = None
    for k, m in enumerate(_bars(uc, w)):
        x = m & (torch.where(left, e(flags[:, 7 + k]), e(flags[:, k])) > 0.5)
        out = x if out is None else out | x
    return out


def sign_ink(i):
    """Symbol colour that stands out from rainbow colour i: dark on orange, yellow and green, white on the others."""
    return 0.03 if i % 7 in (1, 2, 3) else 1.0


def fpv_camera_pose(pos, quat, uptilt_deg, offset=(0.0, 0.0, 0.0)):
    """Camera rigidly mounted on the drone, pitched up by uptilt_deg. `offset` is the mount point in the body frame.
    uptilt_deg is a number, or a tensor (N,) for a different tilt per env."""
    if torch.is_tensor(uptilt_deg):
        half = torch.deg2rad(uptilt_deg.to(quat.dtype)) / 2
        z = torch.zeros_like(half)
        tilt = torch.stack([torch.cos(half), z, -torch.sin(half), z], -1)
    else:
        half = math.radians(uptilt_deg) / 2
        tilt = torch.tensor([math.cos(half), 0.0, -math.sin(half), 0.0], device=quat.device, dtype=quat.dtype)
    cam_quat = quat_mul(quat, tilt.expand_as(quat))
    if any(offset):
        off = torch.tensor(offset, device=pos.device, dtype=pos.dtype)
        pos = pos + quat_rotate(quat, off.expand_as(pos))
    return pos, cam_quat


def _axes(q):
    """Columns of the body->world matrix as three tuples of (N,1,1) tensors."""
    w, x, y, z = (q[:, i, None, None] for i in range(4))
    return ((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _inv(d):
    return 1.0 / torch.where(d.abs() < 1e-7, torch.full_like(d, 1e-7), d)


def _mix(a, b, w):
    """Per-channel a + (b-a)*w for colour triples."""
    return tuple(x + (y - x) * w for x, y in zip(a, b))


def _pick(cond, a, b):
    return tuple(torch.where(cond, x, y) for x, y in zip(a, b))


def _box(o, d, half, light):
    """Slab test against an origin-centred box. Returns hit mask, t, and the unclamped n.L of the hit face."""
    near, far, ndl = [], [], []
    for k in range(3):
        inv = _inv(d[k])
        c, r = -o[k] * inv, half[k] * inv.abs()
        near.append(c - r)
        far.append(c + r)
        ndl.append(-torch.sign(d[k]) * light[k])
    t0 = torch.maximum(torch.maximum(near[0], near[1]), near[2])
    t1 = torch.minimum(torch.minimum(far[0], far[1]), far[2])
    lam = torch.where(t0 == near[0], ndl[0], torch.where(t0 == near[1], ndl[1], ndl[2]))
    return (t0 < t1) & (t0 > NEAR), t0, lam


def _pack(tensors, n):
    """Flatten a dict of per-env tensors into one (n,P) buffer plus its layout. Metal allows only 31 buffers a kernel."""
    layout, flat, k = [], [], 0
    for name, x in tensors.items():
        x = x.expand(n, *x.shape[1:])
        size = x[0].numel()
        layout.append((name, k, size, tuple(x.shape[1:])))
        flat.append(x.reshape(n, size).float())
        k += size
    return torch.cat(flat, 1), tuple(layout)


def _trace(packed, layout, u, v, pix, geom):
    """Returns rgb (N,H,W,3) in [0,1] and depth (N,H,W). `geom` and `layout` are static Python values."""
    h_in, border, depth, lo, hi, marks, numbers = geom
    app = {name: packed[:, k:k + size].view(-1, *shape) for name, k, size, shape in layout}
    cam_pos, cam_quat, gate_pos, gate_yaw, cyl_xy, cyl_r, cyl_h, box_pos, box_half, box_yaw = (app[k] for k in (
        "cam_pos", "cam_quat", "gate_pos", "gate_yaw", "cyl_xy", "cyl_r", "cyl_h", "box_pos", "box_half", "box_yaw"))
    cyl_on, box_on = app["cyl_on"] > 0.5, app["box_on"] > 0.5
    drone_pos, drone_quat = app.get("drone_pos"), app.get("drone_quat")
    e = lambda x: x[:, None, None]                              # (N,) -> (N,1,1)
    rgb_of = lambda x: tuple(e(x[:, i]) for i in range(3))      # (N,3) -> colour triple
    fwd, left, up = _axes(cam_quat)
    if "fov" in app:                                            # per-env lens: scale the image plane, tan(hfov/2) / tan(hfov0/2)
        k = e(app["fov"][:, 0])
        u, v, pix = u * k, v * k, pix * k
    o = tuple(e(cam_pos[:, i]) for i in range(3))
    d = tuple(fwd[i] + left[i] * u + up[i] * v for i in range(3))
    d = tuple(torch.where(x.abs() < 1e-7, 1e-7, x) for x in d)  # axis-parallel rays: keep sign(d) and 1/d consistent
    L = rgb_of(app["light"])
    amb, tex = e(app["ambient"]), e(app["tex"])
    shade = lambda lam: amb + (1 - amb) * lam.clamp(min=0.0)

    # --- sky: vertical gradient on the ray elevation
    horizon, zenith = rgb_of(app["horizon"]), rgb_of(app["zenith"])
    inv_len = torch.rsqrt(_dot(d, d))
    col = _mix(horizon, zenith, (d[2] * inv_len * 1.6).clamp(0.0, 1.0))
    best = torch.full_like(d[0], FAR)

    # --- ground z=0. Checker contrast fades once a pixel's footprint approaches the cell size (no moire).
    inv_z = _inv(d[2])
    t = -o[2] * inv_z
    x, y = o[0] + t * d[0], o[1] + t * d[1]
    foot = t * t * pix / o[2].abs().clamp(min=0.05)
    def checker(cell):
        s = torch.floor(x / cell) + torch.floor(y / cell)
        return (s - 2 * torch.floor(s * 0.5) - 0.5) * (1 - foot / cell).clamp(0.0, 1.0)
    w = 0.5 + 0.75 * checker(tex) + 0.25 * checker(tex * 0.25)
    inside = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
    g = _mix(rgb_of(app["ground_a"]), rgb_of(app["ground_b"]), w)
    s = shade(L[2]) * torch.where(inside, 1.0, 0.7)
    if drone_pos is not None:    # soft contact shadow straight below the drone: the main height cue in chase views
        r2 = (x - e(drone_pos[:, 0])) ** 2 + (y - e(drone_pos[:, 1])) ** 2
        s = s * (1 - 0.65 * ((0.24 - r2.sqrt()) * 12).clamp(0.0, 1.0))
    hit = (d[2] < 0) & (t > NEAR) & (t < best)
    col = _pick(hit, tuple(c * s for c in g), col)
    best = torch.where(hit, t, best)

    # --- arena walls: only inward faces, so a chase camera outside the arena still sees in
    ix, iy = _inv(d[0]), _inv(d[1])
    px, py = torch.where(d[0] > 0, hi[0], lo[0]), torch.where(d[1] > 0, hi[1], lo[1])
    qx, qy = torch.where(d[0] > 0, lo[0], hi[0]), torch.where(d[1] > 0, lo[1], hi[1])
    tx, ty = (px - o[0]) * ix, (py - o[1]) * iy
    t = torch.minimum(tx, ty)
    enter = torch.maximum((qx - o[0]) * ix, (qy - o[1]) * iy)
    z = o[2] + t * d[2]
    along = torch.where(tx < ty, o[1] + t * d[1], o[0] + t * d[0])
    cell = 2.0 * tex
    chk = torch.floor(along / cell) + torch.floor(z / cell)
    chk = (chk - 2 * torch.floor(chk * 0.5) - 0.5) * (1 - t * pix / cell * 2).clamp(0.0, 1.0)
    lam = torch.where(tx < ty, -torch.sign(d[0]) * L[0], -torch.sign(d[1]) * L[1])
    s = shade(lam) * (1 + 0.28 * chk) * torch.where(z > hi[2] - 0.15, 0.6, 1.0)      # dark rail on top
    hit = (t > enter) & (t > NEAR) & (z >= 0) & (z <= hi[2]) & (t < best)
    col = _pick(hit, tuple(c * s for c in rgb_of(app["wall"])), col)
    best = torch.where(hit, t, best)

    # --- vertical capped cylinders
    a = d[0] * d[0] + d[1] * d[1]
    inv_a = 1.0 / a.clamp(min=1e-9)
    for i in range(cyl_r.shape[1]):
        ox, oy, r, h = o[0] - e(cyl_xy[:, i, 0]), o[1] - e(cyl_xy[:, i, 1]), e(cyl_r[:, i]), e(cyl_h[:, i])
        b = ox * d[0] + oy * d[1]
        disc = b * b - a * (ox * ox + oy * oy - r * r)
        t = (-b - disc.clamp(min=0.0).sqrt()) * inv_a
        z = o[2] + t * d[2]
        side = (disc > 0) & (z >= 0) & (z <= h) & (t > NEAR)
        tc = (h - o[2]) * inv_z
        cx, cy = ox + tc * d[0], oy + tc * d[1]
        cap = (o[2] > h) & (tc > NEAR) & (cx * cx + cy * cy <= r * r)
        lam = ((ox + t * d[0]) * L[0] + (oy + t * d[1]) * L[1]) / r
        band = torch.floor(z / (0.5 * tex))                     # horizontal bands: cue for vertical motion
        s = torch.where(cap, shade(L[2]), shade(lam) * (0.78 + 0.22 * (band - 2 * torch.floor(band * 0.5))))
        t = torch.where(cap, tc, t)
        hit = (side | cap) & e(cyl_on[:, i]) & (t < best)
        col = _pick(hit, tuple(c * s for c in rgb_of(app["cyl"][:, i % app["cyl"].shape[1]])), col)
        best = torch.where(hit, t, best)

    def yaw_frame(yaw, centre):
        c, s = torch.cos(e(yaw)), torch.sin(e(yaw))
        rot = lambda p: (c * p[0] + s * p[1], c * p[1] - s * p[0], p[2])
        return rot(tuple(o[k] - e(centre[:, k]) for k in range(3))), rot(d), rot(L)

    def gate_frame(i):
        if "gate_pitch" not in app:
            return yaw_frame(gate_yaw[:, i], gate_pos[:, i])
        trig = tuple(f(e(a[:, i])) for a in (gate_yaw, app["gate_pitch"], app["gate_roll"]) for f in (torch.cos, torch.sin))
        rot = lambda p: to_gate(*p, *trig)
        return rot(tuple(o[k] - e(gate_pos[:, i, k]) for k in range(3))), rot(d), rot(L)

    # --- yawed boxes
    for i in range(box_yaw.shape[1]):
        ob, db, lb = yaw_frame(box_yaw[:, i], box_pos[:, i])
        ok, t, lam = _box(ob, db, tuple(e(box_half[:, i, k]) for k in range(3)), lb)
        hit = ok & e(box_on[:, i]) & (t < best)
        s = shade(lam)
        col = _pick(hit, tuple(c * s for c in rgb_of(app["box"][:, i % app["box"].shape[1]])), col)
        best = torch.where(hit, t, best)

    # --- gates: outer box minus square tunnel
    h_out = h_in + border
    for i in range(gate_yaw.shape[1]):
        og, dg, lg = gate_frame(i)
        inv = tuple(_inv(x) for x in dg)
        c = tuple(-p * q for p, q in zip(og, inv))
        r = tuple(q.abs() for q in inv)
        fx = c[0] - 0.5 * depth * r[0]
        t0 = torch.maximum(fx, torch.maximum(c[1] - h_out * r[1], c[2] - h_out * r[2]))
        t1 = torch.minimum(c[0] + 0.5 * depth * r[0], torch.minimum(c[1] + h_out * r[1], c[2] + h_out * r[2]))
        ey, ez = c[1] + h_in * r[1], c[2] + h_in * r[2]
        s0 = torch.maximum(c[1] - h_in * r[1], c[2] - h_in * r[2])
        s1 = torch.minimum(ey, ez)
        start = t0.clamp(min=NEAR)                              # first point of the ray inside the outer box
        in_tunnel = (s0 < start) & (start < s1)
        t = torch.where(in_tunnel, s1, t0)                      # inner faces are seen where the ray leaves the tunnel
        ok = (t0 < t1) & (t < t1) & (t > NEAR)
        # shading: rays leave the tunnel through a face whose visible normal is also -sign(d)
        on_x = ~in_tunnel & (t0 == fx)
        on_y = torch.where(in_tunnel, ey < ez, (t0 == c[1] - h_out * r[1]))
        sgn = tuple(-torch.sign(dg[k]) * lg[k] for k in range(3))
        lam = torch.where(on_x, sgn[0], torch.where(on_y, sgn[1], sgn[2]))
        # front (approach side, x<0): vivid colour with a white rim round the opening. Back: near-black diagonal hatching.
        hy, hz = og[1] + t * dg[1], og[2] + t * dg[2]
        rim = torch.maximum(hy.abs(), hz.abs()) < h_in + 0.22 * border
        hatch = torch.floor((hy + hz) * 5.0)
        hatch = (hatch - 2 * torch.floor(hatch * 0.5)) * 0.45 + 0.12
        if numbers:                                             # colour follows the gate's number (per env, worked out in render())
            base = rgb_of(app["gate_rgb"][:, i])
        elif marks:
            base = rgb_of(app["gate"][:, i % 7])
        elif "gate_last" in app:                                # long track: the finish gate has the second colour
            k = app["gate_last"][:, i, None]
            base = rgb_of(app["gate"][:, 0] * (1 - k) + app["gate"][:, 1] * k)
        else:
            base = rgb_of(app["gate"][:, i])
        front = tuple(torch.where(rim, 0.95, b) for b in base)
        if "gate_glow" in app:                                  # LED strip: 0.2 m dashes round the front face in the LED colour
            g = e(app["gate_glow"][:, i])                       # (led_rgb, else the gate's), brightness 0.35 + 0.65 glow (glow 1: the
            per = torch.where(hy.abs() >= hz.abs(), hz, hy)     # next gate, flashing); glow < 0: no LEDs on this gate
            dash = (torch.remainder(torch.floor(per * 5.0), 2.0) < 1) & ~rim & (torch.maximum(hy.abs(), hz.abs()) > h_in + 0.4 * border)
            dash = dash & (g >= 0)
            led = rgb_of(app["led_rgb"]) if "led_rgb" in app else base
            front = tuple(torch.where(dash, (0.35 + 0.65 * g) * (0.45 + 0.55 * b) + 0.5 * g * (1 - b), f) for b, f in zip(led, front))
        is_back = on_x & (dg[0] < 0)
        # the frame is partly self-lit (racing gates are bright fabric or LED), so it never goes black in shade
        s = 0.55 + 0.45 * shade(lam)
        if "gate_glow" in app:                                  # LEDs are self-lit
            s = torch.maximum(s, e(app["gate_glow"][:, i]))
        face = tuple(s * torch.where(is_back, b * hatch, torch.where(on_x, f, b * 0.7)) for b, f in zip(base, front))
        if numbers:                                             # sign with the number; the reader's right is -y
            y, z = og[1] + fx * dg[1], og[2] + fx * dg[2] - h_out - SIGN_HALF
            if "sign_side" in app:                              # a gate stacked above: the sign stands beside the frame instead
                sd = e(app["sign_side"][:, i])
                y = torch.where(sd != 0, og[1] + fx * dg[1] - sd * (h_out + SIGN_HALF), y)
                z = torch.where(sd != 0, og[2] + fx * dg[2], z)
            S = SIGN_HALF
            sym = _number_lit(app["gate_lit"][:, i], -y, z, e)
            ink = 0.03                                          # dark digits on the orange board
            s, back = 0.55 + 0.45 * shade(sgn[0]), dg[0] < 0
            sign = (torch.maximum(y.abs(), z.abs()) < S) & (fx > NEAR)
            face = tuple(torch.where(sign, s * torch.where(back, 0.2 * b, torch.where(sym, ink, b)), f) for b, f in zip(base, face))
            ok, t = ok | sign, torch.where(sign, fx, t)
        elif marks:                                             # sign: the board's faces lie in those of the frame
            y, z = og[1] + fx * dg[1], og[2] + fx * dg[2] - h_out - SIGN_HALF
            if "sign_side" in app:
                sd = e(app["sign_side"][:, i])
                y = torch.where(sd != 0, og[1] + fx * dg[1] - sd * (h_out + SIGN_HALF), y)
                z = torch.where(sd != 0, og[2] + fx * dg[2], z)
            ay, q, kind = y.abs(), y * y + z * z, SYMBOLS[i % 4]
            m, S = torch.maximum(ay, z.abs()), SIGN_HALF
            sym = {"plain": m < 0, "circle": q < (0.72 * S) ** 2, "square": m < 0.62 * S,
                   "triangle": (z > -0.62 * S) & (1.75 * ay + z < 0.8 * S)}[kind]
            chk = torch.floor(y / (0.5 * S)) + torch.floor(z / (0.5 * S))
            fin = e(app["gate_last"][:, i]) > 0.5               # finish: chequered sign instead of a symbol
            ink = torch.where(fin, torch.where(chk - 2 * torch.floor(chk * 0.5) > 0.5, 1.0, 0.03), sign_ink(i))
            sym, s, back = sym | fin, 0.55 + 0.45 * shade(sgn[0]), dg[0] < 0
            sign = (m < S) & (fx > NEAR)                        # a ray through both meets the sign first
            face = tuple(torch.where(sign, s * torch.where(back, 0.2 * b, torch.where(sym, ink, b)), f) for b, f in zip(base, face))
            ok, t = ok | sign, torch.where(sign, fx, t)
        hit = ok & (t < best)
        col = _pick(hit, face, col)
        best = torch.where(hit, t, best)

    # --- optional drone: X of two arms, body, nose and four rotor discs (front pair green, rear pair red)
    if drone_pos is not None:
        ax = _axes(drone_quat)
        rel = tuple(o[k] - e(drone_pos[:, k]) for k in range(3))
        ob, db, lb = (tuple(_dot(w3, ax[k]) for k in range(3)) for w3 in (rel, d, L))
        q = math.sqrt(0.5)
        rot = lambda p: (q * (p[0] + p[1]), q * (p[1] - p[0]), p[2])    # frame with both arms along the axes
        oa, da, la = rot(ob), rot(db), rot(lb)
        shift = lambda p, dx, dz: (p[0] - dx, p[1], p[2] - dz)
        arm = 0.125
        parts = ((oa, da, la, (arm, 0.012, 0.008), (0.16, 0.16, 0.18)),
                 (oa, da, la, (0.012, arm, 0.008), (0.16, 0.16, 0.18)),
                 (shift(ob, 0.0, 0.012), db, lb, (0.055, 0.03, 0.022), (0.92, 0.92, 0.95)),
                 (shift(ob, 0.065, 0.012), db, lb, (0.014, 0.014, 0.014), (1.0, 0.85, 0.1)))
        for op, dp, lp, half, c in parts:
            ok, t, lam = _box(op, dp, half, lp)
            hit = ok & (t < best)
            s = shade(lam)
            col = _pick(hit, tuple(k * s for k in c), col)
            best = torch.where(hit, t, best)
        t = (0.02 - oa[2]) * _inv(da[2])
        hx, hy = oa[0] + t * da[0], oa[1] + t * da[1]
        # rotors sit at (+-arm,0) and (0,+-arm) here; +x is front-left, -y is front-right
        near2 = torch.minimum((hx.abs() - arm) ** 2 + hy ** 2, (hy.abs() - arm) ** 2 + hx ** 2)
        hit = (near2 < 0.062 ** 2) & (t > NEAR) & (t < best)
        rotor = _pick(hx - hy > 0, (0.15, 0.95, 0.35), (0.95, 0.15, 0.15))
        col = _pick(hit, rotor, col)
        best = torch.where(hit, t, best)

    # --- haze towards the horizon colour, exposure
    haze = torch.where(best < FAR, 1 - torch.exp(-best * e(app["haze"])), 0.0)
    gain = e(app["gain"])
    col = tuple((c * gain).clamp(0.0, 1.0) for c in _mix(col, horizon, haze))
    return torch.stack(col, -1), best


class Renderer:
    """Batched camera. Appearance is shared by all envs until randomize_appearance() gives each env its own."""

    COMPILE_RAYS = 2_000_000     # compile=None: use the fused kernel from this many rays per call on a GPU
    # fuse everything into as few kernels as possible instead of materialising full-size intermediates
    FUSE = {"realize_opcount_threshold": 1_000_000, "realize_reads_threshold": 1_000_000, "max_fusion_size": 1_000_000}

    def __init__(self, course_cfg, width, height, hfov_deg, device, compile=None, seed=0, supersample=1):
        """supersample=k traces k*k rays per pixel: rgb is averaged, depth is the nearest of the samples."""
        self.width, self.height, self.device = width, height, torch.device(device)
        self.ss = supersample
        width, height = width * supersample, height * supersample           # traced size from here on
        self.focal = 0.5 * width / math.tan(math.radians(hfov_deg) / 2)     # traced px
        self.u = (-(torch.arange(width, device=device, dtype=torch.float32) + 0.5 - width / 2) / self.focal)[None, None]
        self.v = (-(torch.arange(height, device=device, dtype=torch.float32) + 0.5 - height / 2) / self.focal)[None, :, None]
        c = course_cfg
        self.geom = (float(c.gate_half), float(c.gate_border), float(c.gate_depth),
                     tuple(map(float, c.bounds_lo)), tuple(map(float, c.bounds_hi)), getattr(c, "marks", False),
                     getattr(c, "numbers", False))
        from .track import cfg_tilted
        self.tilt = cfg_tilted(c)        # draw gate_pitch / gate_roll of the course state (else the yaw-only code, as before)
        # stacked gates (three-gate power loops): signs of gates with another gate above stand beside the frame (sign_sides)
        self.stacked = (getattr(c, "pl3_share", 0) > 0 or getattr(c, "split_share", 0) > 0 or (getattr(c, "layout", None) is not None and bool(_stacked(c.layout)))) \
            and (self.geom[5] or self.geom[6])
        self.compile = compile
        self._compiled = None
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        light = torch.tensor([-0.45, 0.35, 0.82])
        default = dict(
            gate=torch.tensor(RAINBOW if self.geom[5] else (ORANGE,) * 7 if self.geom[6] else GATE_COLORS),
            cyl=torch.tensor([CYL_COLORS[i % 4] for i in range(max(1, c.num_cyl))]),
            box=torch.tensor([BOX_COLORS[i % 2] for i in range(max(1, c.num_box))]),
            ground_a=torch.tensor([0.24, 0.30, 0.24]), ground_b=torch.tensor([0.50, 0.56, 0.46]),
            wall=torch.tensor([0.66, 0.66, 0.70]),
            horizon=torch.tensor([0.80, 0.87, 0.94]), zenith=torch.tensor([0.35, 0.56, 0.86]),
            light=light / light.norm(), ambient=torch.tensor(0.45), tex=torch.tensor(1.0),
            haze=torch.tensor(0.008), gain=torch.tensor(1.0))
        self.default_appearance = {k: x[None].float().to(self.device) for k, x in default.items()}
        self.appearance = dict(self.default_appearance)
        self.hfov = float(hfov_deg)
        self.fov_scale = None        # (N,) after set_fov(); None = every env has the lens given here

    def set_fov(self, hfov_deg, mask=None):
        """Per-env horizontal field of view in degrees: a tensor (N,), set where mask (N,) is True (everywhere if None).
        Image size and pixel aspect stay fixed; only the focal length changes. Until this is first called, render() is unchanged."""
        tan = lambda x: torch.tan(torch.deg2rad(x) / 2)
        h = torch.as_tensor(hfov_deg, dtype=torch.float32, device=self.device)
        k = tan(h) / tan(torch.tensor(self.hfov, device=self.device))      # same float32 path, so the nominal lens gives exactly 1
        if mask is None:
            self.fov_scale = k.reshape(-1).clone()
            return
        old = torch.ones(mask.shape[0], device=self.device) if self.fov_scale is None else self.fov_scale
        self.fov_scale = torch.where(mask, k.expand_as(old), old)

    def randomize_appearance(self, mask, level):
        """Resample the look of envs where mask (N,) is True. level: float or (N,), 0 = default look, 1 = full range.

        After the first call the renderer holds per-env tensors, so render() must then get the same N.
        """
        n, base = mask.shape[0], self.default_appearance
        lv = torch.as_tensor(level, dtype=torch.float32, device=self.device).expand(n)

        def put(key, value):
            m = mask.view(-1, *[1] * (value.dim() - 1))
            self.appearance[key] = torch.where(m, value, self.appearance[key].expand_as(value))

        def rand(key):       # uniform in [-1,1] * level, shaped like the appearance entry
            shape = (n,) + base[key].shape[1:]
            r = torch.rand(shape, device=self.device, generator=self._gen) * 2 - 1
            return r * lv.view(-1, *[1] * (len(shape) - 1))

        # rainbow neighbours are as little as 0.37 apart in their most different channel, so at 0.22 they could swap
        if self.geom[6]:                                  # numbered gates: 7 orange variants, jittered in hue, saturation, value
            hsv = [c + a * rand("gate")[..., k] for k, (c, a) in enumerate(zip(ORANGE_HSV, ORANGE_JITTER))]
            put("gate", hsv_to_rgb(hsv[0], hsv[1].clamp(0.0, 1.0), hsv[2].clamp(0.05, 1.0)))
        amps = dict(gate=0.12 if self.geom[5] else 0.22, cyl=0.45, box=0.45, ground_a=0.22, ground_b=0.3, wall=0.3, horizon=0.2, zenith=0.3)
        if self.geom[6]:
            del amps["gate"]
        for key, amp in amps.items():
            put(key, (base[key] + amp * rand(key)).clamp(0.02, 1.0))
        light = base["light"] + 0.9 * rand("light")
        light = torch.stack((light[:, 0], light[:, 1], light[:, 2].abs().clamp(min=0.15)), -1)
        put("light", light / light.norm(dim=-1, keepdim=True))
        put("ambient", base["ambient"] + 0.25 * rand("ambient"))
        for key, octaves in dict(tex=1.0, haze=1.5, gain=0.7).items():       # log-uniform
            put(key, base[key] * torch.exp2(octaves * rand(key)))

    def render(self, course_state, cam_pos, cam_quat, drone_pos=None, drone_quat=None, gate_num=None, gate_glow=None, led_rgb=None):
        """-> uint8 rgb (N,H,W,3), float depth (N,H,W) in metres along the optical axis (FAR for sky).
        gate_num (N,G): numbers shown on the gates with CourseCfg.numbers (default: slot + 1).
        gate_glow (N,G) in [0, 1]: draw LED strips on the gate fronts, this bright (e.g. 1 flashing on the next gate, 0 elsewhere);
        a negative value draws no LEDs on that gate. led_rgb (N,3) or (3,): LED colour (default: each gate's own colour)."""
        s, n = course_state, cam_pos.shape[0]
        use = self.compile
        if use is None:
            use = self.device.type != "cpu" and n * self.u.numel() * self.v.numel() >= self.COMPILE_RAYS
        fn = _trace
        if use:
            if self._compiled is None:
                # every image size and batch size is its own kernel; past the default of 8 torch silently goes eager
                torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
                self._compiled = torch.compile(_trace, dynamic=False, options=self.FUSE)
            fn = self._compiled
        with torch.no_grad():
            tensors = dict(cam_pos=cam_pos, cam_quat=cam_quat)
            for k in ("gate_pos", "gate_yaw", "cyl_xy", "cyl_r", "cyl_h", "cyl_on", "box_pos", "box_half", "box_yaw", "box_on"):
                tensors[k] = getattr(s, k)
            if getattr(s, "gate_last", None) is not None:
                tensors["gate_last"] = s.gate_last
            if self.tilt and getattr(s, "gate_pitch", None) is not None:
                tensors["gate_pitch"], tensors["gate_roll"] = s.gate_pitch, s.gate_roll
            if self.stacked:
                tensors["sign_side"] = sign_sides(s.gate_pos, s.gate_yaw, self.geom[0] + self.geom[1])
            if self.fov_scale is not None:
                tensors["fov"] = self.fov_scale[:, None]
            if self.geom[6]:                    # numbered gates: per-gate colour and digit flags, once per frame
                G = s.gate_yaw.shape[1]
                num = gate_num if gate_num is not None else torch.arange(1, G + 1, device=self.device, dtype=torch.float32)[None]
                num = num.expand(n, G).float()
                pal = self.appearance["gate"].expand(n, -1, -1)                         # (n,7,3)
                ci = torch.remainder(num - 1, 7).long()
                tensors["gate_rgb"] = pal.gather(1, ci[..., None].expand(-1, -1, 3))
                tensors["gate_lit"] = number_flags(num)
                tensors["gate_num"] = num       # the Metal kernel (fastrender) works out colour and digits from the number itself
            if gate_glow is not None:
                tensors["gate_glow"] = gate_glow
                if led_rgb is not None:
                    tensors["led_rgb"] = torch.as_tensor(led_rgb, dtype=torch.float32, device=self.device).reshape(-1, 3)
            tensors.update(self.appearance)
            if drone_pos is not None:
                tensors.update(drone_pos=drone_pos, drone_quat=drone_quat)
            packed, layout = _pack(tensors, n)
            args = (packed, layout, self.u, self.v, 1.0 / self.focal, self.geom)
            from . import fastrender
            from .metal import use_fused
            metal = use_fused(self.device) and fastrender.supported(layout, self.geom)
            try:
                rgb, depth = fastrender.trace(*args) if metal else fn(*args)   # Metal kernel; DRONERL_FUSED=0: PyTorch
            except Exception as err:
                if metal or not use or self.compile:  # Metal or eager failed, or compilation was demanded explicitly
                    raise
                warnings.warn(f"compiled renderer failed, continuing with the ~35x slower eager path: {str(err)[:300]}")
                self.compile = False
                rgb, depth = _trace(*args)
            if self.ss > 1:
                rgb = F.avg_pool2d(rgb.permute(0, 3, 1, 2), self.ss).permute(0, 2, 3, 1)
                depth = -F.max_pool2d(-depth[:, None], self.ss)[:, 0]
            return (rgb * 255 + 0.5).to(torch.uint8), depth
