"""Named courses from plain geometry: shapes, rule check and a small file format. CPU only, no policy involved.

A shape is a list of leg headings plus gate heights. Gates stand `leg` metres apart along them, facing the bisector of their two
legs. Track places the obstacles, so courses made here and random training courses follow the same rules (track.py).

File format: JSON with the field names of the course files in demos.py. SI units, angles in rad.
    name, marks           marks: rainbow colours and symbols in gate order (render.gate_style); false = orange, blue finish
    start_pos, start_yaw
    gate_pos  (G,3)       centres of the openings in flying order
    gate_yaw  (G,)        pass direction
    cylinders (2G,4)      x, y, radius, height; rows 2k and 2k+1 belong to the leg that ends at gate k; null = empty slot
    boxes     (G,7)       centre x, y, z, half extents x, y, z, yaw; row k belongs to the leg that ends at gate k; null = empty
    optional (read_file / write_file / to_arrays only; save() and load() check the rules of upright two-slot courses):
    gate_pitch, gate_roll (G,)   tilted or flat gates (CourseState; a dive's flat gates have pitch -pi/2), absent = upright
    leg_cyl, leg_box      obstacle slots per leg when not 2 and 1 (generator 2: 5 and 2)
"""
from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import torch

from .track import MovingTrackState, Track, TrackCfg, TrackState, gate_motion_at, motion_at, per_leg, zmotion_at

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


SHAPES = dict(slalom=(_slalom, 10), zigzag=(_zigzag, 12), oval=(_oval, 14), spiral=(_spiral, 18), hairpins=(_hairpins, 14),
              stairs=(_stairs, 9), sprint=(_sprint, 8))            # with the default number of gates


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
    head, z = f(n, leg)
    h = torch.deg2rad(torch.tensor(head, dtype=torch.float32)) * side
    step = torch.stack((h.cos(), h.sin()), 1) * torch.tensor([RUN_UP] + [leg] * (n - 1))[:, None]
    p = torch.cat((torch.zeros(1, 2), step.cumsum(0)))
    p = p - (p.amin(0) + p.amax(0)) / 2
    cfg = TrackCfg(fixed_gates=n, yaw_jitter_deg=(0.0, 0.0))
    z = cfg.gate_z[0] + (cfg.gate_z[1] - cfg.gate_z[0]) * (torch.tensor(z, dtype=torch.float32) + lift).clamp(0, 1)
    t = torch.linspace(0, 1, Track.LEG_POINTS)[:, None]
    return _Fixed(dict(p=p[None], head=h[None], z=z[None], pts=(p[:-1, None] + t * step[:, None])[None]), cfg, seed).sample(torch.tensor([obstacles]))


# ------------------------------------------------------------------ rules
def problems(st: TrackState, cfg: TrackCfg | None = None, i=0) -> list[str]:
    """Every broken rule of course i, in words; empty when it is legal. Written independently of the code that places things."""
    cfg, out, eps = cfg or TrackCfg(), [], 0.01
    n = int(st.n_gates[i])
    need = lambda ok, text: None if ok else out.append(text)
    g, yaw = st.gate_pos[i, :n].cpu().double(), st.gate_yaw[i, :n].cpu().double()
    p = torch.cat((st.start_pos[i:i + 1, :2].cpu().double(), g[:, :2]))
    cyl, box = st.cyl_on[i].cpu(), st.box_on[i].cpu()
    xy = torch.cat((st.cyl_xy[i].cpu()[cyl], st.box_pos[i, :, :2].cpu()[box])).double()
    R = torch.cat((st.cyl_r[i].cpu()[cyl], st.box_half[i, :, :2].cpu()[box].norm(dim=1))).double()
    leg = torch.cat((torch.where(cyl)[0] // 2, torch.where(box)[0]))
    name = [f"cylinder {int(k)}" for k in torch.where(cyl)[0]] + [f"box {int(k)}" for k in torch.where(box)[0]]
    need(n >= cfg.min_gates, f"{n} gates, at least {cfg.min_gates} needed")
    if not all(bool(torch.isfinite(v).all()) for v in (g, yaw, p, st.start_pos[i], st.start_yaw[i], xy, R)):
        return out + ["a number is not finite"]
    # arena and heights
    lo, hi = (torch.tensor(b[:2], dtype=torch.float64) for b in (cfg.bounds_lo, cfg.bounds_hi))
    size = p.amax(0) - p.amin(0)
    need(((p >= lo + RUN_OFF - 0.45) & (p <= hi - RUN_OFF + 0.45)).all(),
         f"course of {size[0]:.0f} x {size[1]:.0f} m leaves less than {RUN_OFF:.0f} m run-off in the arena; fewer gates or shorter legs")
    if out:
        return out                                                # everything else would only repeat it
    for k in range(n):
        need(cfg.gate_z[0] - eps <= g[k, 2] <= cfg.gate_z[1] + eps, f"gate {k + 1} at height {g[k, 2]:.2f} m, allowed {cfg.gate_z}")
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
        for k in torch.where(torch.hypot(torch.relu(x.abs() - cfg.gate_clear), y) < r + cfg.corridor_half - eps)[0].tolist():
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
        if len(c["gate_pos"]) != n or len(c.get("cylinders", ())) > 2 * n or len(c.get("boxes", ())) > n:
            raise ValueError(f"{path}: {n} gates need {n} gate_pos rows, at most {2 * n} cylinders and {n} boxes")
        pad = lambda rows, m, empty: torch.tensor([list(x or empty) for x in rows] + [empty] * (m - len(rows)), dtype=torch.float32)[None]
        on = lambda rows, m: torch.tensor([x is not None for x in rows] + [False] * (m - len(rows)))[None]
        cyl, box = c.get("cylinders", []), c.get("boxes", [])
        C, B = pad(cyl, 2 * G, [0.0, 0.0, 0.1, 0.1]), pad(box, G, [0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.0])
        st = TrackState(
            gate_pos=pad(c["gate_pos"], G, [0.0, 0.0, -500.0]), gate_yaw=torch.tensor([c["gate_yaw"] + [0.0] * (G - n)]).float(),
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


# ------------------------------------------------------------------ exact arrays (recorded flights, live flying)
def to_arrays(st: TrackState, i=0, name="", marks=False, numbers=False) -> dict:
    """Course i as float32 numpy arrays with the fields of the file format (empty slots are rows of NaN). Unlike save(), nothing is
    rounded and no rule is checked, so a course rebuilt by from_arrays() is bit-identical to the one flown.
    Tilted or flat gates (dives, tilt_share) add gate_pitch and gate_roll (G,), rad, as in CourseState; courses whose gates are all
    upright leave them out (from_arrays then gives zeros, exactly what such a state holds).
    Courses with other than 2 cylinder and 1 box slots per leg (generator 2) add leg_cyl and leg_box; leg k owns cylinder rows
    leg_cyl k .. leg_cyl k + leg_cyl - 1 and box rows likewise. Moving courses (MovingTrackState) give the centre of each
    obstacle's motion as its position and add cyl_motion (rows as cylinders) and box_motion (rows as boxes): (a_x, a_y, w, phase)
    of xy(t) = centre + a sin(w t + phase), t the time since the start (track.motion_at); zeros for still or empty slots.
    Sliding gates add gate_motion (G,5) = (a_x, a_y, a_z, w, phase) of centre(t) = gate_pos + a sin(w t + phase) (track.gate_motion_at),
    gate_pos then holding the centre of the motion of a sliding gate; bobbing boxes add box_zmotion (rows as boxes, 3) = (a, w, phase)
    of z(t) = z + a sin(w t + phase), the boxes' z then the centre height. Both only when some gate slides / box bobs (26 Dec 2026).
    numbers: the gates show their numbers (renderer only). (Slots per leg, motion and numbers: the format of the radio branch,
    worktree-agent-a5e3a593097417757 d59f5f6, so flights from either branch load in both.)"""
    n = int(st.n_gates[i])
    C, B = per_leg(st)
    moving = isinstance(st, MovingTrackState)
    slot = lambda x, on: np.where(on.cpu().numpy()[:, None], x.cpu().numpy(), np.nan).astype(np.float32)
    cxy = st.cyl_c[i] if moving else st.cyl_xy[i]
    bpos = torch.cat((st.box_c[i], st.box_pos[i, :, 2:]), 1) if moving else st.box_pos[i]
    bob = moving and bool((st.box_zmv[i, :B * n, 0] != 0).any())
    slide = moving and bool((st.gate_mv[i, :n, :3] != 0).any())
    if bob:                                                         # centre height of bobbing boxes, the current one of others
        bpos = torch.cat((bpos[:, :2], torch.where(st.box_zmv[i, :, 0] != 0, st.box_cz[i], bpos[:, 2])[:, None]), 1)
    gpos = st.gate_pos[i, :n]
    if slide:                                                       # centre of sliding gates (gate_c is not kept for standing ones)
        gpos = torch.where((st.gate_mv[i, :n, :3] != 0).any(-1, keepdim=True), st.gate_c[i, :n], gpos)
    cyl = torch.cat((cxy, st.cyl_r[i, :, None], st.cyl_h[i, :, None]), 1)[:C * n]
    box = torch.cat((bpos, st.box_half[i], st.box_yaw[i, :, None]), 1)[:B * n]
    con, bon = st.cyl_on[i, :C * n], st.box_on[i, :B * n]
    out = dict(name=str(name), marks=bool(marks), start_pos=st.start_pos[i].cpu().numpy().astype(np.float32),
               start_yaw=np.float32(st.start_yaw[i].cpu()), gate_pos=gpos.cpu().numpy().astype(np.float32),
               gate_yaw=st.gate_yaw[i, :n].cpu().numpy().astype(np.float32),
               cylinders=slot(cyl, con), boxes=slot(box, bon))
    pitch, roll = st.gate_pitch[i, :n].cpu().numpy().astype(np.float32), st.gate_roll[i, :n].cpu().numpy().astype(np.float32)
    if np.any(pitch != 0) or np.any(roll != 0):
        out.update(gate_pitch=pitch, gate_roll=roll)
    if (C, B) != (2, 1):
        out.update(leg_cyl=C, leg_box=B)
    if moving:
        still = lambda mv, on: np.where(on.cpu().numpy()[:, None], mv.cpu().numpy(), 0.0).astype(np.float32)
        out.update(cyl_motion=still(st.cyl_mv[i, :C * n], con), box_motion=still(st.box_mv[i, :B * n], bon))
        if bob:
            out["box_zmotion"] = still(st.box_zmv[i, :B * n], bon)
        if slide:
            out["gate_motion"] = st.gate_mv[i, :n].cpu().numpy().astype(np.float32)
    if numbers:
        out["numbers"] = True
    return out


def is_tilted(c: dict) -> bool:
    """Does this course dict have a gate that is not upright?"""
    return any(k in c and np.size(c[k]) and bool(np.any(np.asarray(c[k]) != 0)) for k in ("gate_pitch", "gate_roll"))


def is_moving(c: dict) -> bool:
    """Does any obstacle of this course dict move?"""
    return any(k in c and np.size(c[k]) and bool(np.any(np.asarray(c[k])[:, 2] != 0)) for k in ("cyl_motion", "box_motion"))


def from_arrays(courses: list, cols=0, legs=None, moving=None) -> TrackState:
    """TrackState (N = len(courses), CPU) from to_arrays() dicts, padded to max(gates, cols) columns like Track pads its layouts.
    No rule check: flights may be recorded on courses the generator would not make.
    gate_pitch / gate_roll are carried when a course has them (zeros otherwise and in padded columns): without them a flat dive
    gate would be upright in the physics, the checks and the picture.
    legs: (cylinder, box) slots per leg of the result, at least those of every course (default: the largest among them). A course
    with fewer slots per leg keeps its obstacles in the first slots of each leg, the rest empty: Track's observation window and
    check pick the same obstacles either way. moving: return a MovingTrackState (default: when a course has motion arrays);
    courses without motion stand still in it. Sliding gates (gate_motion) and bobbing boxes (box_zmotion) start at their time-0
    positions, as Track.advance(0) puts them."""
    G = max([cols] + [len(c["gate_yaw"]) for c in courses])
    C = max([legs[0] if legs else 0] + [int(c.get("leg_cyl", 2)) for c in courses])
    B = max([legs[1] if legs else 0] + [int(c.get("leg_box", 1)) for c in courses])
    if legs and (C, B) != tuple(legs):
        raise ValueError(f"a course has more obstacle slots per leg than legs={tuple(legs)}")
    if moving is None:
        moving = any(k in c for c in courses for k in ("cyl_motion", "box_motion", "gate_motion", "box_zmotion"))
    E_CYL, E_BOX = [0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.0]
    parts = []
    for c in courses:
        n = len(c["gate_yaw"])
        ck, bk = int(c.get("leg_cyl", 2)), int(c.get("leg_box", 1))
        f = lambda key, w: np.asarray(c[key] if key in c else np.zeros((0, w)), dtype=np.float32).reshape(-1, w)
        cyl, box = f("cylinders", 4), f("boxes", 7)
        cmv, bmv = f("cyl_motion", 4), f("box_motion", 4)
        bzm, gmv = f("box_zmotion", 3), f("gate_motion", 5)
        if (len(bzm) and len(bzm) != len(box)) or (len(gmv) and len(gmv) != n):
            raise ValueError("box_zmotion needs one row per box row, gate_motion one per gate")
        if len(c["gate_pos"]) != n or len(cyl) > ck * n or len(box) > bk * n:
            raise ValueError(f"{n} gates need {n} gate_pos rows, at most {ck * n} cylinders and {bk * n} boxes")
        if (len(cmv) and len(cmv) != len(cyl)) or (len(bmv) and len(bmv) != len(box)):
            raise ValueError("cyl_motion / box_motion need one row per cylinder / box row")

        def slots(x, k, K, empty):
            """Rows of k slots per leg (at most k n of them) -> K slots per leg over G legs, missing rows empty."""
            e = np.asarray(empty, dtype=np.float32)
            x = np.concatenate([x, np.tile(e, (k * n - len(x), 1))]).reshape(n, k, -1)
            x = np.concatenate([x, np.tile(e, (n, K - k, 1))], 1)
            return np.concatenate([x, np.tile(e, (G - n, K, 1))]).reshape(G * K, -1)

        def per_gate(key):
            x = np.asarray(c[key], dtype=np.float32).reshape(-1) if key in c else np.zeros(n, dtype=np.float32)
            if len(x) != n:
                raise ValueError(f"{key} has {len(x)} values for {n} gates")
            return np.concatenate([x, np.zeros(G - n, dtype=np.float32)])
        con, bon = ~np.isnan(slots(cyl, ck, C, [np.nan] * 4)).any(1), ~np.isnan(slots(box, bk, B, [np.nan] * 7)).any(1)
        Cy = np.where(con[:, None], slots(cyl, ck, C, E_CYL), E_CYL)
        Bx = np.where(bon[:, None], slots(box, bk, B, E_BOX), E_BOX)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
        kw = dict(
            gate_pos=t(np.concatenate([np.asarray(c["gate_pos"], dtype=np.float32).reshape(n, 3), np.tile([0.0, 0.0, -500.0], (G - n, 1))])),
            gate_yaw=t(np.concatenate([np.asarray(c["gate_yaw"], dtype=np.float32), np.zeros(G - n, dtype=np.float32)])),
            gate_pitch=t(per_gate("gate_pitch")), gate_roll=t(per_gate("gate_roll")),
            cyl_xy=t(Cy[:, :2]), cyl_r=t(Cy[:, 2]), cyl_h=t(Cy[:, 3]), cyl_on=torch.from_numpy(con)[None],
            box_pos=t(Bx[:, :3]), box_half=t(Bx[:, 3:6]), box_yaw=t(Bx[:, 6]), box_on=torch.from_numpy(bon)[None],
            start_pos=t(np.asarray(c["start_pos"], dtype=np.float32)), start_yaw=torch.tensor([float(c["start_yaw"])], dtype=torch.float32),
            n_gates=torch.tensor([n]), gate_last=t((np.arange(G) == n - 1).astype(np.float32)))
        if moving:
            mv = lambda x, k, K, on: t(np.where(on[:, None], slots(x if len(x) else np.zeros((0, 4), np.float32), k, K, [0.0] * 4), 0.0))
            kw.update(cyl_c=kw["cyl_xy"], box_c=kw["box_pos"][..., :2], cyl_mv=mv(cmv, ck, C, con), box_mv=mv(bmv, bk, B, bon))
            zero = torch.zeros(1, 1)                                         # positions at time 0, as Track.advance puts them
            kw["cyl_xy"] = motion_at(kw["cyl_c"], kw["cyl_mv"], zero)[0]
            zm = t(np.where(bon[:, None], slots(bzm if len(bzm) else np.zeros((0, 3), np.float32), bk, B, [0.0] * 3), 0.0))
            gm = t(np.concatenate([gmv if len(gmv) else np.zeros((n, 5), np.float32), np.zeros((G - n, 5), np.float32)]))
            kw.update(box_cz=kw["box_pos"][..., 2].clone(), box_zmv=zm, gate_c=kw["gate_pos"], gate_mv=gm)
            bz = zmotion_at(kw["box_cz"], zm, zero)[0][..., None]
            kw["box_pos"] = torch.cat((motion_at(kw["box_c"], kw["box_mv"], zero)[0], bz), -1)
            kw["gate_pos"] = gate_motion_at(kw["gate_c"], gm, zero)[0]
            parts.append(MovingTrackState(**kw))
        else:
            parts.append(TrackState(**kw))
    return type(parts[0])(**{k: torch.cat([getattr(s, k) for s in parts]) for k in vars(parts[0])})


def read_file(path) -> dict:
    """A course file as to_arrays() would give it (values as written, null -> NaN rows), without the rule check of load().
    Optional fields gate_pitch / gate_roll (tilted or flat gates) and leg_cyl / leg_box (slots per leg) are passed on."""
    with open(path) as f:
        c = json.load(f)
    n = len(c["gate_yaw"])
    rows = lambda key, w: np.array([[math.nan] * w if x is None else x for x in c.get(key, [])] or np.zeros((0, w)), dtype=np.float32)
    out = dict(name=c.get("name", ""), marks=bool(c.get("marks", False)), start_pos=np.array(c["start_pos"], dtype=np.float32),
               start_yaw=np.float32(c["start_yaw"]), gate_pos=np.array(c["gate_pos"], dtype=np.float32).reshape(n, 3),
               gate_yaw=np.array(c["gate_yaw"], dtype=np.float32), cylinders=rows("cylinders", 4), boxes=rows("boxes", 7))
    for k in ("gate_pitch", "gate_roll"):
        if k in c:
            out[k] = np.array(c[k], dtype=np.float32).reshape(n)
    for k in ("leg_cyl", "leg_box"):
        if k in c:
            out[k] = int(c[k])
    return out


def write_file(c: dict, path):
    """Writes to_arrays() output as a course file (rounded to 1 mm / 1 mrad, no rule check). For flights use the arrays in the file."""
    r = lambda x: [round(float(v), 3) for v in np.ravel(x)]
    rows = lambda x: [None if np.isnan(row).any() else r(row) for row in x]
    head = dict(name=c["name"], marks=bool(c["marks"]), start_pos=r(c["start_pos"]), start_yaw=round(float(c["start_yaw"]), 3),
                gate_yaw=r(c["gate_yaw"]))
    if is_tilted(c):                                  # upright courses: the file is exactly as before
        head.update(gate_pitch=[round(float(v), 6) for v in np.ravel(c["gate_pitch"])], gate_roll=[round(float(v), 6) for v in np.ravel(c["gate_roll"])])
    for k in ("leg_cyl", "leg_box"):
        if k in c:
            head[k] = int(c[k])
    body = dict(gate_pos=[r(x) for x in c["gate_pos"]], cylinders=rows(c["cylinders"]), boxes=rows(c["boxes"]))
    text = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in head.items()]
    text += [f" {json.dumps(k)}: [\n  " + ",\n  ".join(map(json.dumps, v)) + "\n ]" for k, v in body.items()]
    with open(path + ".tmp", "w") as f:
        f.write("{\n" + ",\n".join(text) + "\n}\n")
    os.replace(path + ".tmp", path)
