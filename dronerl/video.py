"""Replay videos: chase view with FPV inset, top-down map, text HUD and transmitter sticks.

traj is a dict of CPU tensors for one episode sampled every DT seconds:
    course        CourseState with N=1
    pos(T,3) quat(T,4) vel(T,3) action(T,4) gates_passed(T,)
                  action[t] is the command of the step that ended in state t (dronerl.evaluate records it that way)
    title         optional str shown in the HUD
    cfg           optional CourseCfg (default CourseCfg())
    cam_uptilt    optional FPV camera tilt in degrees (default 20)
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .course import CourseCfg
from .mathutils import quat_rotate
from .render import BOX_COLORS, CYL_COLORS, Renderer, fpv_camera_pose, gate_style

DT = 0.01
CHASE_DIST, CHASE_UP, CHASE_HFOV, FPV_HFOV = 2.3, 0.75, 75.0, 90.0
HOLD = 0.6                       # s, the last frame is held so the outcome can be read
TEXT, MUTED, ACCENT = (240, 243, 247), (165, 175, 188), (255, 214, 64)
PANEL = (16, 20, 27)
_FIELDS = ("gate_pos", "gate_yaw", "gate_tilt", "cyl_xy", "cyl_r", "cyl_h", "cyl_on", "box_pos", "box_half", "box_yaw", "box_on")
_LONG = ("n_gates", "gate_last")      # only long tracks have these


def _smooth(x, sigma_s):
    """Zero-phase Gaussian smoothing over time (T,C), edges replicated."""
    sigma = sigma_s / DT
    half = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-half, half + 1) / sigma) ** 2)
    y = F.pad(x.T[None], (half, half), mode="replicate")
    return F.conv1d(y, (k / k.sum())[None, None].expand(x.shape[1], 1, -1), groups=x.shape[1])[0].T


def _look_quat(d):
    """Roll-free camera orientation whose optical axis points along d (K,3)."""
    h = torch.atan2(d[:, 1], d[:, 0]) / 2
    g = -torch.atan2(d[:, 2], d[:, :2].norm(dim=1)) / 2
    return torch.stack((h.cos() * g.cos(), -h.sin() * g.sin(), h.cos() * g.sin(), h.sin() * g.cos()), -1)


def chase_poses(pos, quat, vel):
    """Camera behind the smoothed direction of travel, looking slightly ahead of the drone."""
    fwd = quat_rotate(quat, torch.tensor([1.0, 0.0, 0.0]).expand_as(pos))
    # the nose direction takes over when the drone is nearly stationary
    heading = _smooth(vel[:, :2] + 0.7 * fwd[:, :2], 0.30)
    heading = heading / heading.norm(dim=1, keepdim=True).clamp(min=1e-3)
    base = _smooth(pos, 0.12)
    cam = torch.cat((base[:, :2] - CHASE_DIST * heading, base[:, 2:] + CHASE_UP), 1)
    cam[:, 2].clamp_(min=0.3)
    target = torch.cat((base[:, :2] + 0.8 * heading, base[:, 2:] + 0.15), 1)
    return cam, _look_quat(target - cam)


class _Map:
    """Top-down map, x to the right and y up. Static parts are drawn once. Upright gates are bars with an arrow in the pass
    direction; tilted ones are drawn as their footprint, and steep ones (45 deg or more) carry a white triangle instead of the
    arrow, pointing up the map when the gate is flown upwards and down the map when it is flown downwards. A long track is cropped to the course and fitted
    into width x height; gates and the drone keep the pixel size they have on the two-gate map, whatever the scale."""

    def __init__(self, course, cfg, pos, width, height, font):
        self.lo, hi = cfg.bounds_lo, cfg.bounds_hi
        n = int(course.n_gates[0]) if hasattr(course, "n_gates") else course.gate_yaw.shape[1]
        long = hasattr(course, "n_gates")
        self.k = width / (hi[0] - self.lo[0])
        self.unit = 1.0                               # size of the symbols in metres of map
        if long:
            m, cap = 0.065 * width, 0.05 * width      # px: room for the gate numbers all round and the caption on top
            pts = torch.cat((course.gate_pos[0, :n, :2], pos[:, :2]))
            a, b = pts.amin(0), pts.amax(0)
            size = (b - a).clamp(min=1.0)
            self.k = min((width - 2 * m) / float(size[0]), (height - 2 * m - cap) / float(size[1]), width / 35)
            w2 = torch.maximum(size / 2 + m / self.k, torch.tensor([0.42, 0.3]) * width / 2 / self.k)      # the caption must fit
            self.lo, hi = ((a + b) / 2 - w2).tolist(), ((a + b) / 2 + w2).tolist()
            hi[1] += cap / self.k
            self.unit = max(1.0, width / 50 / self.k)
        self.grid = next(g for g in (5, 10, 20, 50) if g * self.k >= width / 25)
        self.ss = 2                                   # supersampling for smooth lines
        self.size = (round((hi[0] - self.lo[0]) * self.k), round((hi[1] - self.lo[1]) * self.k))
        self.hi_y = hi[1]
        img = Image.new("RGB", (self.size[0] * self.ss, self.size[1] * self.ss), (30, 37, 46))
        dr = ImageDraw.Draw(img)
        w, h = img.size
        for x in range(int(np.ceil(self.lo[0] / self.grid)) * self.grid, int(hi[0]) + 1, self.grid):
            dr.line([self.px(x, self.lo[1]), self.px(x, hi[1])], fill=(48, 57, 69), width=1)
        for y in range(int(np.ceil(self.lo[1] / self.grid)) * self.grid, int(hi[1]) + 1, self.grid):
            dr.line([self.px(self.lo[0], y), self.px(hi[0], y)], fill=(48, 57, 69), width=1)
        rgb = lambda c: tuple(int(255 * v) for v in c)
        for i in range(course.cyl_r.shape[1]):
            if course.cyl_on[0, i]:
                (x, y), r = course.cyl_xy[0, i].tolist(), float(course.cyl_r[0, i])
                dr.ellipse([self.px(x - r, y + r), self.px(x + r, y - r)], fill=rgb(CYL_COLORS[i % 4]))
        for i in range(course.box_yaw.shape[1]):
            if course.box_on[0, i]:
                c, half = course.box_pos[0, i, :2], course.box_half[0, i, :2]
                corners = [self._rot(c, course.box_yaw[0, i], sx * half[0], sy * half[1])
                           for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                dr.polygon([self.px(*p) for p in corners], fill=rgb(BOX_COLORS[i % 2]), outline=(150, 140, 130))
        u = self.unit
        for i in range(n):
            c, yaw = course.gate_pos[0, i], course.gate_yaw[0, i]
            col, symbol = gate_style(i, i == n - 1, getattr(cfg, "marks", False))
            # lifted a little when marked: indigo would vanish on the dark map
            w2, col = cfg.gate_half + cfg.gate_border, rgb([0.25 + 0.75 * v for v in col] if getattr(cfg, "marks", False) else col)
            tilt = float(getattr(course, "gate_tilt", torch.zeros(1, n))[0, i])
            again = i > 0 and bool((course.gate_pos[0, i] == course.gate_pos[0, i - 1]).all() and yaw == course.gate_yaw[0, i - 1])
            if again:                                                               # power loop through the same gate: a ring, number opposite
                (x, y), r = self.px(*self._rot(c, yaw, 1.0 * u, 0)), 0.8 * u * self.k * self.ss
                dr.ellipse([x - r, y - r, x + r, y + r], outline=(250, 250, 250), width=2 * self.ss)
            elif tilt == 0:
                a, b = self._rot(c, yaw, 0, w2 * u), self._rot(c, yaw, 0, -w2 * u)
                dr.line([self.px(*a), self.px(*b)], fill=col, width=5 * self.ss)
            else:                                                                   # footprint: the top edge leans back by sin(tilt)
                lean = -np.sin(tilt) * w2 * u
                foot = [self._rot(c, yaw, sz * lean, sy * w2 * u) for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                dr.polygon([self.px(*p) for p in foot], outline=col, width=4 * self.ss)
            if again:
                pass
            elif abs(tilt) < np.pi / 4:
                tip = [self._rot(c, yaw, u * x, u * y) for x, y in ((1.3, 0), (0.6, 0.4), (0.6, -0.4))]
                dr.polygon([self.px(*p) for p in tip], fill=col)                    # required pass direction
            else:                                                                   # up or down through it
                (x, y), r, sgn = self.px(float(c[0]), float(c[1])), 0.55 * w2 * u * self.k * self.ss, 1 if tilt > 0 else -1
                dr.polygon([(x, y - sgn * r), (x + 0.9 * r, y + sgn * 0.6 * r), (x - 0.9 * r, y + sgn * 0.6 * r)], fill=(250, 250, 250), outline=col)
            # number on the left of the gate; on a long track on the outside of the turn, away from the flight path
            right = long and 0 < i < n - 1 and float(torch.sin(course.gate_yaw[0, i + 1] - course.gate_yaw[0, i - 1])) > 0
            right = right if not again else not prev                               # a looped gate: its second number on the other side
            prev = right
            at = self.px(*self._rot(c, yaw, 0, (w2 + 0.9) * u * (-1 if right else 1)))
            dr.text(at, str(i + 1), fill=col, font=font, anchor="mm")
            if symbol == "finish":                                                  # chequered line across the finish gate
                for j in range(6):
                    q = [self._rot(c, yaw, 0, w2 * u * (1 - (j + e) / 3)) for e in (0, 1)]
                    dr.line([self.px(*p) for p in q], fill=(250, 250, 250) if j % 2 else (10, 10, 10), width=3 * self.ss)
            elif symbol != "plain":                                                 # the gate's symbol drawn round its number
                r, (x, y) = 0.75 * font.size, at
                if symbol == "circle":
                    dr.ellipse([x - r, y - r, x + r, y + r], outline=col, width=self.ss)
                elif symbol == "square":
                    dr.rectangle([x - r, y - r, x + r, y + r], outline=col, width=self.ss)
                else:
                    dr.polygon([(x, y - 1.9 * r), (x + 1.6 * r, y + 0.9 * r), (x - 1.6 * r, y + 0.9 * r)], outline=col, width=self.ss)
        self.trail = [self.px(*p) for p in pos[:, :2].tolist()]
        dr.line(self.trail, fill=(88, 99, 114), width=self.ss)                      # whole flight, faint
        self.base = img

    @staticmethod
    def _rot(c, yaw, dx, dy):
        s, k = float(torch.sin(yaw)), float(torch.cos(yaw))
        return float(c[0]) + k * float(dx) - s * float(dy), float(c[1]) + s * float(dx) + k * float(dy)

    def px(self, x, y):
        return ((x - self.lo[0]) * self.k * self.ss, (self.hi_y - y) * self.k * self.ss)

    def draw(self, i, xy, yaw):
        img = self.base.copy()
        dr = ImageDraw.Draw(img)
        if i > 0:
            dr.line(self.trail[:i + 1], fill=ACCENT, width=2 * self.ss)
        c = torch.as_tensor(xy)
        dr.polygon([self.px(*self._rot(c, yaw, self.unit * p[0], self.unit * p[1])) for p in ((0.95, 0), (-0.55, 0.55), (-0.25, 0), (-0.55, -0.55))],
                   fill=(255, 255, 255))
        return img.resize(self.size, Image.LANCZOS)


def top_view(course, cfg, title="", width=900, height=760):
    """Map of course 0 without a flight, as a PIL image: the faint line joins start and gates, the white arrow is the start."""
    n, start = int(course.n_gates[0]), course.start_pos[0]
    route = torch.cat((start[None], course.gate_pos[0, :n]))
    m = _Map(course, cfg, route, width, height, ImageFont.load_default(width // 50 * 2))
    img = m.draw(0, start[:2].tolist(), course.start_yaw[0])
    z, tilt = course.gate_pos[0, :n, 2], course.gate_tilt[0, :n]
    steep = [f"{int((tilt > 0.785).sum())} flown up", f"{int((tilt < -0.785).sum())} down"] if (tilt.abs() > 0.785).any() else []
    loops = int(((course.gate_pos[0, 1:n] - course.gate_pos[0, :n - 1]).norm(dim=1) < cfg.loop_dist).sum())
    steep += [f"{loops} power loop" + "s" * (loops > 1)] if loops else []
    ImageDraw.Draw(img).text((12, 10), f"{title}: {n} gates, {(route[1:] - route[:-1]).norm(dim=1).sum():.0f} m, gate heights {z.min():.1f} to "
                             f"{z.max():.1f} m, {m.grid} m grid" + "".join(", " + x for x in steep), fill=TEXT, font=ImageFont.load_default(width // 55))
    return img


def stick_xy(action):
    """Transmitter sticks (mode 2) for an action [thrust, roll, pitch, yaw rate]: (x, y) of the left and of the right stick in
    -1..1, x to the right and y up. Positive roll is right side down and positive pitch nose down, as on the radio, but
    positive yaw turns left. Throttle has no centre: -1 is the bottom."""
    thrust, roll, pitch, yaw = (min(1.0, max(-1.0, float(v))) for v in action)
    return (-yaw, thrust), (roll, pitch)


def _sticks(action, px):
    """Panel with both sticks, the vertical axis named above the box and the horizontal one below. Supersampled."""
    ss, w, h = 3, px(230), px(152)
    img = Image.new("RGBA", (w * ss, h * ss), PANEL + (205,))
    dr, font = ImageDraw.Draw(img), ImageFont.load_default(px(15) * ss)
    half, knob = px(48) * ss, px(8) * ss
    for cx, (x, y), up, side in zip((px(62) * ss, (w - px(62)) * ss), stick_xy(action), ("THROTTLE", "PITCH"), ("YAW", "ROLL")):
        cy, reach = h * ss // 2, half - knob
        dr.rectangle([cx - half, cy - half, cx + half, cy + half], fill=(30, 37, 46), outline=(62, 70, 82), width=ss)
        dr.line([cx - reach, cy, cx + reach, cy], fill=(62, 70, 82), width=ss)
        dr.line([cx, cy - reach, cx, cy + reach], fill=(62, 70, 82), width=ss)
        kx, ky = cx + x * reach, cy - y * reach
        dr.ellipse([kx - knob, ky - knob, kx + knob, ky + knob], fill=ACCENT)
        dr.text((cx, cy - half - px(13) * ss), up, fill=MUTED, font=font, anchor="mm")
        dr.text((cx, cy + half + px(13) * ss), side, fill=MUTED, font=font, anchor="mm")
    return img.resize((w, h), Image.LANCZOS)


def _frames(traj, fps, slowmo, width, height, device=None, ui=1.0):
    """Yield (height, width, 3) uint8 frames. ui scales text and insets relative to the frame height."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = traj.get("cfg") or CourseCfg()
    uptilt = float(traj.get("cam_uptilt", 20.0))
    pos, quat, vel, action = (traj[k].detach().float().cpu() for k in ("pos", "quat", "vel", "action"))
    gates = traj["gates_passed"].cpu()
    course = SimpleNamespace(**{k: getattr(traj["course"], k).cpu() for k in _FIELDS + (_LONG if hasattr(traj["course"], "n_gates") else ())})
    n_gates = int(course.n_gates[0]) if hasattr(course, "n_gates") else 2
    if hasattr(course, "n_gates"):                    # every slot costs a ray test per pixel: drop the empty ones
        for kind in ("cyl", "box"):
            on = getattr(course, kind + "_on")[0]
            keep = torch.where(on)[0] if on.any() else torch.tensor([0])
            for f in _FIELDS:
                if f.startswith(kind):
                    setattr(course, f, getattr(course, f)[:, keep])
        for f in ("gate_pos", "gate_yaw", "gate_tilt", "gate_last"):
            setattr(course, f, getattr(course, f)[:, :n_gates])
    T = pos.shape[0]
    cam, cam_q = chase_poses(pos, quat, vel)
    fpv, fpv_q = fpv_camera_pose(pos, quat, uptilt)

    # output frame times, linearly interpolated between simulation samples
    n = max(1, int((T - 1) * DT * fps * slowmo) + 1)
    s = (torch.arange(n) / (fps * slowmo * DT)).clamp(max=T - 1)
    i0 = s.long().clamp(max=max(T - 2, 0))
    i1, w = (i0 + 1).clamp(max=T - 1), (s - i0)[:, None]

    def lerp(x):
        a, b = x[i0], x[i1]
        if x.shape[1] == 4:                           # quaternion: same hemisphere, renormalise
            b = torch.where((a * b).sum(1, keepdim=True) < 0, -b, b)
            return F.normalize(a + (b - a) * w, dim=1)
        return a + (b - a) * w

    p, q, speed = lerp(pos), lerp(quat), lerp(vel).norm(dim=1)
    act = torch.lerp(action[i0], action[i1], w).clamp(-1, 1)      # not lerp(): that takes 4 columns for a quaternion
    views = [lerp(x) for x in (cam, cam_q, fpv, fpv_q)]
    fwd = quat_rotate(q, torch.tensor([1.0, 0.0, 0.0]).expand_as(p))
    yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
    throttle = (act[:, 0] + 1) / 2

    k = height / 720 * ui
    px = lambda v: max(1, round(v * k))
    font, big, small = (ImageFont.load_default(px(v)) for v in (19, 26, 15))
    m = px(16)
    ss = 1 if device == "cpu" else 2                  # 2x2 supersampling
    fw, fh = px(400) // 2 * 2, px(260) // 2 * 2
    chase_r = Renderer(cfg, width, height, CHASE_HFOV, device, supersample=ss)
    fpv_r = Renderer(cfg, fw, fh, FPV_HFOV, device, supersample=ss)
    tmap = _Map(course, cfg, pos, px(456), height - 3 * m - fh - 4, ImageFont.load_default(px(17) * 2))
    batch = max(1, min(8, 16_000_000 // (width * height * ss * ss)))
    dev_course = SimpleNamespace(**{f: getattr(course, f).expand(batch, *getattr(course, f).shape[1:]).contiguous().to(device)
                                    for f in vars(course)})

    def shoot(r, a, b, with_drone, idx):
        extra = (p[idx].to(device), q[idx].to(device)) if with_drone else ()
        rgb, _ = r.render(dev_course, a[idx].to(device), b[idx].to(device), *extra)
        return rgb.cpu().numpy()

    title = traj.get("title")

    def label(dr, x, y, text):                        # small caption on a solid tab
        box = dr.textbbox((x, y), text, font=small)
        dr.rectangle([x, y, box[2] + px(8), y + px(22)], fill=PANEL)
        dr.text((x + px(5), y + px(11)), text, fill=TEXT, font=small, anchor="lm")

    for start in range(0, n, batch):
        idx = torch.arange(start, start + batch).clamp(max=n - 1)      # padded, so every batch has the same shape
        chase_im, fpv_im = shoot(chase_r, *views[:2], True, idx), shoot(fpv_r, *views[2:], False, idx)
        for j in range(min(batch, n - start)):
            f = start + j
            t = int(s[f] + 1e-3)
            img = Image.fromarray(chase_im[j])
            dr = ImageDraw.Draw(img, "RGBA")

            x0, y0 = width - m - fw, m                                  # FPV, top right
            img.paste(Image.fromarray(fpv_im[j]), (x0, y0))
            dr.rectangle([x0 - 2, y0 - 2, x0 + fw + 1, y0 + fh + 1], outline=PANEL, width=2)
            label(dr, x0, y0, f"FPV CAMERA  (tilted up {uptilt:.0f}\N{DEGREE SIGN})")

            mw, mh = tmap.size                                          # map, bottom right
            x0, y0 = width - m - mw, height - m - mh
            img.paste(tmap.draw(t, p[f].tolist()[:2], yaw[f]), (x0, y0))
            dr.rectangle([x0 - 2, y0 - 2, x0 + mw + 1, y0 + mh + 1], outline=PANEL, width=2)
            label(dr, x0, y0, f"TOP VIEW  ({tmap.grid} m grid)")

            rows = [("Time", f"{float(s[f]) * DT:.2f} s"), ("Speed", f"{float(speed[f]):.1f} m/s"),
                    ("Height", f"{float(p[f, 2]):.1f} m"), ("Gates", f"{int(gates[t])} / {n_gates}"),
                    ("Throttle", f"{100 * float(throttle[f]):.0f} %")]
            pw, rh = px(230), px(29)
            if title:
                pw = max(pw, int(dr.textlength(title, font=font)) + px(28))
            top = m + (px(34) if title else px(8))
            dr.rectangle([m, m, m + pw, top + rh * len(rows) + px(22)], fill=PANEL + (205,))
            if title:
                dr.text((m + px(14), m + px(19)), title, fill=TEXT, font=font, anchor="lm")
            for r, (name, val) in enumerate(rows):
                y = top + rh * r + rh // 2
                dr.text((m + px(14), y), name, fill=MUTED, font=font, anchor="lm")
                fill = ACCENT if name == "Gates" and int(gates[t]) else TEXT
                dr.text((m + pw - px(14), y), val, fill=fill, font=big if name == "Speed" else font, anchor="rm")
            y = top + rh * len(rows) + px(4)                            # throttle bar
            bar = pw - 2 * px(14)
            dr.rectangle([m + px(14), y, m + px(14) + bar, y + px(8)], fill=(62, 70, 82))
            dr.rectangle([m + px(14), y, m + px(14) + bar * float(throttle[f]), y + px(8)], fill=ACCENT)
            sticks = _sticks(act[f], px)
            img.paste(sticks, (m, top + rh * len(rows) + px(30)), sticks)
            label(dr, m, height - m - px(22), "CHASE VIEW" + (f"   {slowmo:g}x slow motion" if slowmo > 1 else ""))
            frame = np.asarray(img)
            yield frame
    for _ in range(int(HOLD * fps)):
        yield frame


def _encode(frames, path, fps, size, crf):
    out = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                      macro_block_size=2, quality=None,
                                      output_params=["-crf", str(crf), "-preset", "medium", "-movflags", "+faststart"])
    out.send(None)
    try:
        for f in frames:
            out.send(np.ascontiguousarray(f))
    finally:
        out.close()


def write_replay(traj, path, fps=50, slowmo=1.0, width=1280, height=720, device=None):
    """Write an H.264 mp4 of one episode. slowmo=2 plays at half speed. Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _encode(_frames(traj, fps, slowmo, width, height, device), path, fps, (width, height), crf=19)
    return path


def write_gif(traj, path, fps=20, slowmo=1.0, width=640, max_mb=9.5, device=None):
    """Write an animated GIF, shrinking it until it is below max_mb. Returns the path.

    GIF delays are whole hundredths of a second, so use an fps that divides 100 (10, 20, 25, 50).
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    height = round(width * 9 / 16 / 2) * 2
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = os.path.join(tmp, "a.mp4")
        _encode(_frames(traj, fps, slowmo, width, height, device, ui=1.3), mp4, fps, (width, height), crf=12)
        w = width
        for _ in range(8):
            vf = (f"scale={w}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];"
                  "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", mp4, "-filter_complex", vf,
                            "-loop", "0", path], check=True)
            mb = os.path.getsize(path) / 1e6
            if mb <= max_mb:
                return path
            w = int(w * min(0.9, (max_mb / mb) ** 0.5)) // 2 * 2
    raise RuntimeError(f"could not get {path} below {max_mb} MB; shorten the clip or lower fps")
