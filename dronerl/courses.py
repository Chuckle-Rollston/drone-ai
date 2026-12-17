"""Named courses from plain geometry: shapes, rule check and a small file format. CPU only, no policy involved.

A shape is a list of leg headings plus gate heights, and optionally gate tilts (course.to_gate: 90 = horizontal, flown up). Gates stand `leg` metres apart along them, facing the bisector of their two
legs. Track places the obstacles, so courses made here and random training courses follow the same rules (track.py).

File format: JSON with the field names of the course files in demos.py. SI units, angles in rad.
    name, marks           marks: rainbow colours and symbols in gate order (render.gate_style); false = orange, blue finish
    start_pos, start_yaw
    gate_pos  (G,3)       centres of the openings in flying order
    gate_yaw  (G,)        pass direction
    gate_tilt (G,)        optional, pitch of the pass direction: pi/2 = horizontal gate flown upwards, -pi/2 downwards
    cylinders (2G,4)      x, y, radius, height; rows 2k and 2k+1 belong to the leg that ends at gate k; null = empty slot
    boxes     (G,7)       centre x, y, z, half extents x, y, z, yaw; row k belongs to the leg that ends at gate k; null = empty
"""
from __future__ import annotations

import json
import math
import random

import numpy as np
import torch

from .track import Track, TrackCfg, TrackState, gate_z_range

RUN_OFF, RUN_UP = 12.0, 8.0       # m: free space round the gates as in Track._route; start to gate 1
MAX_TURN = TrackCfg.turn_deg[1]


# ------------------------------------------------------------------ shapes: (gates, leg length) -> headings in deg, heights 0..1
def _slalom(n, leg):
    return [22 * (-1) ** k for k in range(n)], [0.3] * n


def _zigzag(n, leg):
    return [33 * (-1) ** (k // 2) for k in range(n)], [0.2 + 0.4 * (k % 2) for k in range(n)]


def _oval(n, leg):
    s = np.arange(n) / (n + 1)                                     # the heading of a closed loop of n + 1 equal legs, last one left out
    return list(360 * s - math.degrees(0.28) * np.sin(4 * math.pi * s)), [0.3] * n


def _spiral(n, leg):                                              # inwards and up, neighbouring turns 10.5 m apart
    r0, pitch, th, pts = max(9.0, leg), 10.5 / (2 * math.pi), 0.0, []
    for _ in range(n + 1):
        r = r0 + pitch * th
        pts.append((r * math.cos(th), r * math.sin(th)))
        th += 2 * math.asin(leg / (2 * r + pitch * leg / r))
    d = np.diff(np.array(pts[::-1]), axis=0)
    return list(np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))), list(np.linspace(0.1, 0.9, n))


def _hairpins(n, leg):                                            # two gates on each straight, then 180 deg over three gates
    h, out = 0, []
    for k in range(n):
        out.append(h)
        if k % 4 >= 1:
            h += 60 * (-1) ** (k // 4)
    return out, [0.3] * n


def _stairs(n, leg):
    up = n // 2
    return [5 * (-1) ** k for k in range(n)], [k / up if k <= up else (n - 1 - k) / (n - 1 - up) for k in range(n)]


def _sprint(n, leg):                                              # long straight, one sharp turn before the last two gates
    return [0] * (n - 2) + [68] * 2, [0.2] * n


# with tilted gates. Heights 0..1 span the range allowed for each gate's tilt (track.gate_z_range); first and last gate upright.
def _chimney(n, leg):                                             # horizontal gates flown upwards, each higher than the last
    m = n - 2
    return [0] + [12 * (-1) ** k for k in range(n - 2)] + [0], [0.3] + [k / max(m - 1, 1) for k in range(m)] + [0.3], [0] + [90] * m + [0]


def _dive(n, leg):                                                # horizontal gates flown downwards, each lower than the last
    m = n - 2
    return [0] + [12 * (-1) ** k for k in range(n - 2)] + [0], [0.6] + [1 - k / max(m - 1, 1) for k in range(m)] + [0.2], [0] + [-90] * m + [0]


def _stairwell(n, leg):                                           # switchbacks (as hairpins) up a stairwell: every other gate is a landing flown upwards
    head, _ = _hairpins(n, leg)
    tilt = [90 if 0 < k < n - 1 and k % 2 else 0 for k in range(n)]
    return head, [min(1.0, k / (n - 2)) for k in range(n - 1)] + [0.3], tilt


def _loop(n, leg):                                                # up through one gate, over the top and down through the next, repeat
    tilt = [0] + [(90, -90, 0)[(k - 1) % 3] for k in range(1, n - 1)] + [0]
    return [0] + [10 * (-1) ** k for k in range(n - 1)], [0.2 if t >= 0 else 0.3 for t in tilt], tilt


SHAPES = dict(slalom=(_slalom, 10), zigzag=(_zigzag, 12), oval=(_oval, 14), spiral=(_spiral, 18), hairpins=(_hairpins, 14),
              stairs=(_stairs, 9), sprint=(_sprint, 8),
              chimney=(_chimney, 6), dive=(_dive, 6), stairwell=(_stairwell, 9), loop=(_loop, 8))     # with the default number of gates


class _Fixed(Track):
    """Track whose route is given, so that _sample_chunk only adds yaws, start and obstacles."""

    def __init__(self, route, cfg, seed):
        self.route = route
        super().__init__(1, "cpu", cfg, seed)

    def _route(self, d, n_gates, tries=0):
        return torch.ones(1, dtype=torch.bool), self.route


def make(shape, gates=0, leg=12.0, obstacles=0.5, seed=0) -> TrackState:
    """One course (N=1). obstacles: share of the 3 slots per leg that are wanted. Seed 0 is the plain shape; others also vary
    leg length (up to 10 %), side and height. The result may break the rules: ask problems()."""
    f, n = SHAPES[shape]
    n, side, lift = gates or n, 1, 0.0
    if seed:
        r = random.Random(seed)
        leg, side, lift = leg * r.uniform(0.9, 1.1), r.choice((1, -1)), r.uniform(-0.15, 0.15)
    head, z, *tilt = f(n, leg)
    tilt = torch.deg2rad(torch.tensor(tilt[0] if tilt else [0.0] * n, dtype=torch.float32))
    h = torch.deg2rad(torch.tensor(head, dtype=torch.float32)) * side
    step = torch.stack((h.cos(), h.sin()), 1) * torch.tensor([RUN_UP] + [leg] * (n - 1))[:, None]
    p = torch.cat((torch.zeros(1, 2), step.cumsum(0)))
    p = p - (p.amin(0) + p.amax(0)) / 2
    cfg = TrackCfg(fixed_gates=n, yaw_jitter_deg=(0.0, 0.0))
    lo, hi = gate_z_range(cfg, tilt)
    z = lo + (hi - lo) * (torch.tensor(z, dtype=torch.float32) + lift).clamp(0, 1)
    t = torch.linspace(0, 1, Track.LEG_POINTS)[:, None]
    route = dict(p=p[None], head=h[None], z=z[None], pts=(p[:-1, None] + t * step[:, None])[None], tilt=tilt[None])
    return _Fixed(route, cfg, seed).sample(torch.tensor([obstacles]))


# ------------------------------------------------------------------ rules
def problems(st: TrackState, cfg: TrackCfg | None = None, i=0) -> list[str]:
    """Every broken rule of course i, in words; empty when it is legal. Written independently of the code that places things."""
    cfg, out, eps = cfg or TrackCfg(), [], 0.01
    n = int(st.n_gates[i])
    need = lambda ok, text: None if ok else out.append(text)
    g, yaw, tilt = st.gate_pos[i, :n].cpu().double(), st.gate_yaw[i, :n].cpu().double(), st.gate_tilt[i, :n].cpu().double()
    p = torch.cat((st.start_pos[i:i + 1, :2].cpu().double(), g[:, :2]))
    cyl, box = st.cyl_on[i].cpu(), st.box_on[i].cpu()
    xy = torch.cat((st.cyl_xy[i].cpu()[cyl], st.box_pos[i, :, :2].cpu()[box])).double()
    R = torch.cat((st.cyl_r[i].cpu()[cyl], st.box_half[i, :, :2].cpu()[box].norm(dim=1))).double()
    leg = torch.cat((torch.where(cyl)[0] // 2, torch.where(box)[0]))
    name = [f"cylinder {int(k)}" for k in torch.where(cyl)[0]] + [f"box {int(k)}" for k in torch.where(box)[0]]
    need(n >= cfg.min_gates, f"{n} gates, at least {cfg.min_gates} needed")
    if not all(bool(torch.isfinite(v).all()) for v in (g, yaw, tilt, p, st.start_pos[i], st.start_yaw[i], xy, R)):
        return out + ["a number is not finite"]
    # arena and heights
    lo, hi = (torch.tensor(b[:2], dtype=torch.float64) for b in (cfg.bounds_lo, cfg.bounds_hi))
    size = p.amax(0) - p.amin(0)
    need(((p >= lo + RUN_OFF - 0.45) & (p <= hi - RUN_OFF + 0.45)).all(),
         f"course of {size[0]:.0f} x {size[1]:.0f} m leaves less than {RUN_OFF:.0f} m run-off in the arena; fewer gates or shorter legs")
    if out:
        return out                                                # everything else would only repeat it
    # tilted gates: upright at both ends; higher, so that there is room to pull up under them or to dive in and out again
    deg = torch.rad2deg(tilt)
    for k in range(n):
        need(deg[k].abs() <= 90.1, f"gate {k + 1} tilted by {deg[k]:.0f} deg, allowed -90 to 90")
        need(k not in (0, n - 1) or deg[k].abs() <= 0.1, f"gate {k + 1} is tilted; the first gate and the finish must be upright")
    zlo, zhi = gate_z_range(cfg, tilt)
    for k in range(n):
        need(zlo[k] - eps <= g[k, 2] <= zhi[k] + eps, f"gate {k + 1} at height {g[k, 2]:.2f} m, allowed {zlo[k]:.2f} to {zhi[k]:.2f} for its tilt of {deg[k]:.0f} deg")
    need(1.0 - eps <= st.start_pos[i, 2] <= 1.5 + eps, f"start at height {st.start_pos[i, 2]:.2f} m, allowed 1.0 to 1.5")
    # legs and turns. The start may be up to 0.45 m off the point the run-up was planned from.
    d = p[1:] - p[:-1]
    L, h = d.norm(dim=1), torch.atan2(d[:, 1], d[:, 0])
    off = lambda a, b: float(torch.rad2deg(torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs()))
    need(6.0 <= L[0] <= 10.0, f"{L[0]:.1f} m from start to gate 1, allowed 6 to 10")
    need(off(st.start_yaw[i].cpu(), h[0]) <= 20, "the start does not face gate 1")
    for k in range(1, n):
        need(cfg.leg_min[1] - eps <= L[k] <= cfg.leg_max[1] + eps, f"gates {k} and {k + 1} are {L[k]:.1f} m apart, allowed {cfg.leg_min[1]:.0f} to {cfg.leg_max[1]:.0f}")
        turn = off(h[k], h[k - 1])
        need(turn <= MAX_TURN + (6 if k == 1 else 0.1), f"turn of {turn:.0f} deg at gate {k}, allowed {MAX_TURN:.0f}")
    for k in range(n):
        need(max(off(yaw[k], h[k]), off(yaw[k], h[min(k + 1, n - 1)])) <= MAX_TURN / 2 + cfg.yaw_jitter_deg[1] + (3 if k == 0 else 0.1),
             f"gate {k + 1} does not face along the course")
    t = torch.linspace(0, 1, Track.LEG_POINTS, dtype=torch.float64)[:, None]
    pts = p[:-1, None] + t * d[:, None]
    for a in range(n):
        for b in range(a + 2, n):
            gap = torch.cdist(pts[a], pts[b]).min()
            need(gap >= cfg.leg_clear - (0.45 if a == 0 else eps), f"the legs to gates {a + 1} and {b + 1} come within {gap:.1f} m, allowed {cfg.leg_clear:.0f}")
    # obstacles
    frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
    fine = p[:-1, None] + torch.linspace(0, 1, 50, dtype=torch.float64)[:, None] * d[:, None]
    for j, (q, r, l) in enumerate(zip(xy, R, leg.tolist())):
        if l >= n:
            out.append(f"{name[j]} belongs to leg {l + 1} of {n}")
            continue
        need(((q - r >= lo) & (q + r <= hi)).all(), f"{name[j]} is outside the arena")
        need((q - p[0]).norm() >= r + cfg.start_clear - 0.45, f"{name[j]} is too close to the start")
        rel, c, s = q - g[:, :2], yaw.cos(), yaw.sin()
        x, y = rel[:, 0] * c + rel[:, 1] * s, rel[:, 1] * c - rel[:, 0] * s
        for k in torch.where(torch.hypot(x, y) < r + frame - eps)[0].tolist():
            out.append(f"{name[j]} is too close to the frame of gate {k + 1}")
        clear = cfg.gate_clear + cfg.tilt_clear * tilt.sin().abs()
        for k in torch.where(torch.hypot(torch.relu(x.abs() - clear), y) < r + cfg.corridor_half - eps)[0].tolist():
            out.append(f"{name[j]} blocks the corridor of gate {k + 1}")
        near = (fine - q).norm(dim=-1).amin(1)
        need(near[l] <= 4.5, f"{name[j]} stands {near[l]:.1f} m from its own leg {l + 1}")
        for k in range(n):
            need(k == l or near[k] >= r + 1.7 - (0.45 if k == 0 else 0.15), f"{name[j]} is in the way of leg {k + 1}")
        for m in range(j):
            need((q - xy[m]).norm() >= r + R[m] + cfg.min_gap - eps, f"{name[j]} and {name[m]} are too close together")
    need((st.cyl_r[i].cpu()[cyl] > 0).all() and (st.cyl_h[i].cpu()[cyl] > 0).all() and (st.box_half[i].cpu()[box] > 0).all(), "an obstacle has no size")
    under = (st.box_pos[i, :, 2] - st.box_half[i, :, 2]).cpu()
    for k in torch.where(box & (under.abs() > eps) & (under < cfg.min_gap - eps))[0].tolist():
        out.append(f"box {k} leaves a gap of {under[k]:.1f} m to the ground, allowed 0 or {cfg.min_gap}")
    return out


# ------------------------------------------------------------------ files
def save(st: TrackState, path, name, marks=True, i=0):
    """Write course i. Raises ValueError with all broken rules if it is illegal."""
    if bad := problems(st, i=i):
        raise ValueError(f"{name}: " + "; ".join(bad))
    n = int(st.n_gates[i])
    r = lambda x: [round(float(v), 3) for v in x]
    cyl = torch.cat((st.cyl_xy, st.cyl_r[..., None], st.cyl_h[..., None]), -1)[i]
    box = torch.cat((st.box_pos, st.box_half, st.box_yaw[..., None]), -1)[i]
    rows = dict(gate_pos=[r(x) for x in st.gate_pos[i, :n]],
                cylinders=[r(x) if on else None for x, on in zip(cyl[:2 * n], st.cyl_on[i])],
                boxes=[r(x) if on else None for x, on in zip(box[:n], st.box_on[i])])
    head = dict(name=name, marks=marks, start_pos=r(st.start_pos[i]), start_yaw=r(st.start_yaw[i:i + 1])[0], gate_yaw=r(st.gate_yaw[i, :n]))
    if st.gate_tilt[i, :n].any():                                 # files without tilted gates stay as they were
        head["gate_tilt"] = r(st.gate_tilt[i, :n])
    text = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in head.items()]
    text += [f" {json.dumps(k)}: [\n  " + ",\n  ".join(map(json.dumps, v)) + "\n ]" for k, v in rows.items()]
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(text) + "\n}\n")


def load(*paths) -> TrackState:
    """Course files as one TrackState (N = number of files, CPU), shorter ones padded. Raises ValueError if one is illegal."""
    files = []
    for path in paths:
        with open(path) as f:
            files.append(json.load(f))
    G, parts = max(len(c["gate_yaw"]) for c in files), []
    for path, c in zip(paths, files):
        n = len(c["gate_yaw"])
        if len(c["gate_pos"]) != n or len(c.get("gate_tilt", [0] * n)) != n or len(c.get("cylinders", ())) > 2 * n or len(c.get("boxes", ())) > n:
            raise ValueError(f"{path}: {n} gates need {n} gate_pos rows, at most {2 * n} cylinders and {n} boxes")
        pad = lambda rows, m, empty: torch.tensor([list(x or empty) for x in rows] + [empty] * (m - len(rows)), dtype=torch.float32)[None]
        on = lambda rows, m: torch.tensor([x is not None for x in rows] + [False] * (m - len(rows)))[None]
        cyl, box = c.get("cylinders", []), c.get("boxes", [])
        C, B = pad(cyl, 2 * G, [0.0, 0.0, 0.1, 0.1]), pad(box, G, [0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.0])
        st = TrackState(
            gate_pos=pad(c["gate_pos"], G, [0.0, 0.0, -500.0]), gate_yaw=torch.tensor([c["gate_yaw"] + [0.0] * (G - n)]).float(),
            gate_tilt=torch.tensor([c.get("gate_tilt", [0.0] * n) + [0.0] * (G - n)]).float(),
            cyl_xy=C[..., :2], cyl_r=C[..., 2], cyl_h=C[..., 3], cyl_on=on(cyl, 2 * G),
            box_pos=B[..., :3], box_half=B[..., 3:6], box_yaw=B[..., 6], box_on=on(box, G),
            start_pos=torch.tensor([c["start_pos"]]).float(), start_yaw=torch.tensor([c["start_yaw"]]).float(),
            n_gates=torch.tensor([n]), gate_last=(torch.arange(G) == n - 1).float()[None])
        if bad := problems(st):
            raise ValueError(f"{path}: " + "; ".join(bad))
        parts.append(st)
    return TrackState(**{k: torch.cat([getattr(s, k) for s in parts]) for k in vars(parts[0])})


def track_cfg(*paths) -> TrackCfg:
    """course_cfg for RaceEnv or evaluate() that flies these files: env i gets file i modulo their number."""
    marks = set()
    for path in paths:
        with open(path) as f:
            marks.add(bool(json.load(f).get("marks", True)))
    if len(marks) > 1:
        raise ValueError("the files disagree on marks")
    return TrackCfg(layout=load(*paths), marks=marks.pop())
