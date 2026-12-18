"""Demonstration flights: file format, validation, CSV import and conversion to the teacher's observations.

File format (version 1): one .npz per flight, sampled at 100 Hz. SI units, world frame z up with the ground at z = 0,
body frame FLU (x forward, y left, z up). T samples; K obstacles.

    version    int    1
    source     str    "human" or "policy" (flown by a trained network); there is no default
    rate_hz    float  100
    pos        (T,3)  m, world
    quat       (T,4)  w,x,y,z, body -> world
    vel        (T,3)  m/s, world
    omega      (T,3)  rad/s, body
    action     (T,4)  in [-1,1]: thrust (-1 = idle, 1 = full), roll, pitch, yaw rate command as a fraction of 12, 12, 6 rad/s.
                      Right-handed body axes, so +roll = right side down, +pitch = nose DOWN, +yaw = nose LEFT.
                      action[t] is the command issued at sample t, i.e. chosen from state t and held until t + 1.
    gate_pos   (2,3)  centres of the openings in flying order (the opening is always 1.52 m, see CourseCfg)
    gate_yaw   (2,)   rad; the pass direction is (cos yaw, sin yaw, 0)
    cylinders  (K,4)  x, y, radius, height; standing on the ground; K <= 4
    boxes      (K,7)  centre x, y, z, half extents x, y, z, yaw; K <= 2
    level      float  course difficulty 0..1, NaN if unknown
    info       str    JSON object with free-form provenance (pilot, checkpoint, seed, ...)

Obstacle rows are observation slots, and a row of NaN is an empty slot. The simulator puts cylinder 3 between the start and
gate 1, and cylinders 0-2 and box 0 between the gates (box 1 is either); following that keeps a human course familiar to the network.

Reconstruction (to_observations). The recorded states are written into a RaceEnv, whose observe() builds the vector. What a
log does not contain is rebuilt as follows:
  * motor speeds: the actions are replayed through a nominal QuadSim (no wind, noise or randomisation) whose rigid-body state
    is overwritten with the recorded one at every sample. Only motors, rate controller, latency and battery run freely, so errors
    do not accumulate. A vehicle with nominal parameters is reproduced exactly; otherwise the error is that of the nominal
    mass, latency, motor lag and battery. The replay starts with the motors at hover speed, forgotten within about 0.1 s.
  * action history: the previous recorded actions; before the first sample, the nominal hover command, as after an env reset.
  * next gate: Course.check on the recorded path, the rule the simulator uses. It also finds crashes and misses.
  * wind (critic input only): zero. An unknown level is also entered as zero.

CSV import:  python -m dronerl.demos flight.csv course.json flight.npz --source human     (see from_csv)

Version 2 (dronerl/flights.py) holds flights on long courses flown in the simulator (scripts/fly.py), with the full simulator
state of every sample; load_demo() reads version 1 only and says so for a version 2 file.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from .course import CourseCfg, Reason
from .env import EnvCfg, RaceEnv

VERSION, RATE = 1, 100.0
SOURCES = ("human", "policy")
MIN_SAMPLES = 20
STATE = dict(pos=3, quat=4, vel=3, omega=3, action=4)
COURSE = dict(gate_pos=(2, 3), gate_yaw=(2,))
OBSTACLES = dict(cylinders=4, boxes=7)
KEYS = {"version", "source", "rate_hz", "level", "info", *STATE, *COURSE, *OBSTACLES}


class DemoError(ValueError):
    """A demonstration that cannot be used; the message names the file and the problem."""


@dataclass
class Demo:
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    action: np.ndarray
    gate_pos: np.ndarray
    gate_yaw: np.ndarray
    source: str
    cylinders: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    level: float = math.nan
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.pos)


# ------------------------------------------------------------------ rotations (numpy, batched)
def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _relative_rotvec(a, b):
    """Rotation vector, in the frame of a, that turns a into b the short way."""
    d = _qmul(a * [1, -1, -1, -1], b)
    d = np.where(d[..., :1] < 0, -d, d)
    s = np.linalg.norm(d[..., 1:], axis=-1, keepdims=True)
    return d[..., 1:] * np.where(s > 1e-9, 2 * np.arctan2(s, d[..., :1]) / np.maximum(s, 1e-9), 2.0)


def _slerp(a, b, u):
    r = _relative_rotvec(a, b) * u
    ang = np.linalg.norm(r, axis=-1, keepdims=True)
    return _qmul(a, np.concatenate([np.cos(ang / 2), r * 0.5 * np.sinc(ang / (2 * np.pi))], -1))


# ------------------------------------------------------------------ validation and files
def validate(d: Demo, name="demo") -> Demo:
    """Returns the demo with clean dtypes and unit quaternions, or raises DemoError."""
    def need(ok, msg):
        if not ok:
            raise DemoError(f"{name}: {msg}")

    need(d.source in SOURCES, f"source must be one of {SOURCES}, got {d.source!r}")
    need(isinstance(d.info, dict), "info must be a dict")
    out = dict(source=str(d.source), info=d.info)

    def array(key, shape):
        try:
            x = np.asarray(getattr(d, key), dtype=np.float64)
        except (TypeError, ValueError):
            raise DemoError(f"{name}: {key} is not numeric") from None
        need(x.ndim == len(shape) and all(s in (-1, n) for s, n in zip(shape, x.shape)),
             f"{key} has shape {x.shape}, expected {str(shape).replace('-1', 'any')}")
        return x

    for k, w in STATE.items():
        out[k] = array(k, (-1, w))
    for k, shape in COURSE.items():
        out[k] = array(k, shape)
    T = len(out["pos"])
    for k in STATE:
        need(len(out[k]) == T, f"{k} has {len(out[k])} samples but pos has {T}")
    need(T >= MIN_SAMPLES, f"only {T} samples, need at least {MIN_SAMPLES}")
    for k in (*STATE, *COURSE):
        bad = ~np.isfinite(out[k])
        need(not bad.any(), f"{k} contains NaN or infinity, first at index {tuple(int(i) for i in np.argwhere(bad)[0]) if bad.any() else ''}")

    cfg = CourseCfg()
    lo, hi = np.array(cfg.bounds_lo), np.array(cfg.bounds_hi)
    inside = lambda p: bool(((p >= lo[: p.shape[-1]]) & (p <= hi[: p.shape[-1]])).all())
    need(inside(out["gate_pos"]), f"a gate lies outside the arena {cfg.bounds_lo}..{cfg.bounds_hi}; shift the course and the flight together")
    for k, cap in (("cylinders", cfg.num_cyl), ("boxes", cfg.num_box)):
        x = out[k] = array(k, (-1, OBSTACLES[k]))
        need(len(x) <= cap, f"{len(x)} {k}, at most {cap} fit in the observation")
        empty = np.isnan(x).all(1)
        x = x[~empty]
        need(np.isfinite(x).all(), f"{k} contains NaN or infinity (an empty slot must be NaN in every column)")
        size = x[:, 2:4] if k == "cylinders" else x[:, 3:6]
        need((size > 0).all(), f"{k} has a size that is not positive")
        need(inside(x[:, :2] if k == "cylinders" else x[:, :3]), f"{k}: an obstacle lies outside the arena")

    level = float(d.level)
    need(math.isnan(level) or 0 <= level <= 1, f"level must be in 0..1 or NaN, got {level}")
    out["level"] = level
    a = np.abs(out["action"]).max()
    need(a <= 1 + 1e-6, f"action must lie in [-1,1], largest magnitude is {a:.3g} (are the sticks in raw units?)")
    out["action"] = out["action"].clip(-1, 1)
    nrm = np.linalg.norm(out["quat"], axis=1)
    need(np.abs(nrm - 1).max() < 0.01, f"quat is not a unit quaternion (norm {nrm.min():.3g}..{nrm.max():.3g})")
    out["quat"] = out["quat"] / nrm[:, None]

    check_motion(out, need)
    return Demo(**{k: v.astype(np.float32) if isinstance(v, np.ndarray) else v for k, v in out.items()})


def check_motion(out, need):
    """Checks that pose, velocities and stick commands (arrays in dict out) describe one consistent motion: need(ok, message)
    is called for each test. Used for both file versions."""
    # Pose and rates must describe the same motion. Medians, so that impulsive disturbances and glitches do not matter.
    v_fd = np.diff(out["pos"], axis=0) * RATE
    v = 0.5 * (out["vel"][1:] + out["vel"][:-1])
    e, ref = np.median(np.linalg.norm(v_fd - v, axis=1)), np.median(np.linalg.norm(v_fd, axis=1))
    need(e < 1 + 0.1 * ref, f"vel disagrees with the change of pos by {e:.2f} m/s (median; speed {ref:.2f}): check units, world frame and sample rate")
    w_fd = _relative_rotvec(out["quat"][:-1], out["quat"][1:]) * RATE
    w = 0.5 * (out["omega"][1:] + out["omega"][:-1])
    e, ref = np.median(np.linalg.norm(w_fd - w, axis=1)), np.median(np.linalg.norm(w_fd, axis=1))
    need(e < 0.5 + 0.2 * ref, f"omega disagrees with the change of quat by {e:.2f} rad/s (median; rate {ref:.2f}): check rad/s, body frame and w,x,y,z order")
    # A reversed stick axis is the likeliest import mistake. The rate loop follows a command after roughly 50 ms.
    for i, axis in enumerate(("roll", "pitch", "yaw")):
        cmd, got = out["action"][:-5, i + 1], out["omega"][5:, i]
        if cmd.std() > 0.05 and got.std() > 0.3:
            c = np.corrcoef(cmd, got)[0, 1]
            need(c > -0.4, f"{axis} command and measured {axis} rate are anti-correlated ({c:.2f}): reversed sign? See the axis convention in dronerl/demos.py")


def save_demo(path, demo: Demo):
    path = os.fspath(path)
    if not path.endswith(".npz"):
        raise DemoError(f"{path}: file name must end in .npz")
    d = validate(demo, path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrays = {k: getattr(d, k) for k in (*STATE, *COURSE, *OBSTACLES)}
    tmp = path[:-4] + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, version=VERSION, source=d.source, rate_hz=RATE, level=d.level, info=json.dumps(d.info), **arrays)
    os.replace(tmp, path)


def load_demo(path) -> Demo:
    path = os.fspath(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            f = {k: z[k] for k in z.files}
    except FileNotFoundError:
        raise
    except Exception as e:
        raise DemoError(f"{path}: not a readable .npz file ({e})") from e
    if "version" in f and f["version"].ndim == 0 and int(f["version"]) == 2:
        raise DemoError(f"{path}: a version 2 flight (long course, simulator state); read it with dronerl.flights.load_flight")
    if KEYS - set(f):
        raise DemoError(f"{path}: missing {sorted(KEYS - set(f))}")
    if set(f) - KEYS:
        raise DemoError(f"{path}: unknown keys {sorted(set(f) - KEYS)}")
    for k in ("version", "source", "rate_hz", "level", "info"):
        if f[k].ndim:
            raise DemoError(f"{path}: {k} must be a scalar")
    if f["version"] != VERSION:
        raise DemoError(f"{path}: format version {f['version']}, this code reads version {VERSION}")
    if f["rate_hz"] != RATE:
        raise DemoError(f"{path}: sampled at {f['rate_hz']} Hz, expected {RATE:g} (from_csv resamples)")
    try:
        info, level = json.loads(str(f["info"])), float(f["level"])
    except ValueError as e:
        raise DemoError(f"{path}: info must be JSON and level a number ({e})") from None
    arrays = {k: f[k] for k in (*STATE, *COURSE, *OBSTACLES)}
    return validate(Demo(source=str(f["source"]), level=level, info=info, **arrays), path)


def load_folder(folder) -> tuple[list[str], list[Demo]]:
    """All .npz files of a folder in name order. Reports every bad file in one error."""
    names = sorted(n for n in os.listdir(folder) if n.endswith(".npz"))
    if not names:
        raise DemoError(f"{folder}: no .npz files")
    demos, errors = [], []
    for n in names:
        try:
            demos.append(load_demo(os.path.join(folder, n)))
        except DemoError as e:
            errors.append(str(e))
    if errors:
        raise DemoError(f"{len(errors)} of {len(names)} files are invalid:\n  " + "\n  ".join(errors))
    return names, demos


# ------------------------------------------------------------------ CSV
def _derivative(t, x, diff):
    """Central differences with one-sided ends; diff(a, b) is the increment from a to b."""
    i = np.arange(len(t))
    a, b = np.maximum(i - 1, 0), np.minimum(i + 1, len(t) - 1)
    return diff(x[a], x[b]) / (t[b] - t[a])[:, None]


def from_csv(path, course: dict, source, level=math.nan, info=None, rate_gain=(1.0, 1.0, 1.0), max_gap=0.1) -> Demo:
    """Reads a CSV with a header naming at least
        t, x, y, z, qw, qx, qy, qz, thrust, roll, pitch, yaw      (any order, extra columns ignored)
    and optionally vx, vy, vz (world) and wx, wy, wz (body). t is in seconds at any, even uneven, rate. thrust, roll, pitch and
    yaw follow the action convention above, after rates and expo. rate_gain multiplies roll, pitch, yaw, to flip an axis or to convert
    from another full-scale rate, e.g. (1, 1, -1) for the usual transmitter whose right yaw stick is positive.
    course: dict with gate_pos, gate_yaw and optional cylinders, boxes (rows as in the file format, null = empty slot).

    Poses are interpolated (cubic Hermite, slerp). Sticks are held, not interpolated, because the controller acts on the last
    command received. Missing velocities are central differences of the pose, at the source rate or 100 Hz, whichever is slower.
    Nothing is low-pass filtered: smooth a noisy motion-capture log beforehand."""
    path = os.fspath(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    if not rows:
        raise DemoError(f"{path}: empty file")
    head = [h.strip() for h in rows[0]]
    groups = dict(t=["t"], pos=["x", "y", "z"], quat=["qw", "qx", "qy", "qz"], action=["thrust", "roll", "pitch", "yaw"],
                  vel=["vx", "vy", "vz"], omega=["wx", "wy", "wz"])
    wanted = [c for k in ("t", "pos", "quat", "action") for c in groups[k]]
    if [c for c in wanted if c not in head]:
        raise DemoError(f"{path}: missing columns {[c for c in wanted if c not in head]}; the header is {head}")
    data = {}
    for k, cols in groups.items():
        have = [c for c in cols if c in head]
        if not have:
            continue
        if len(have) < len(cols):
            raise DemoError(f"{path}: {k} needs all of {cols}, found only {have}")
        idx = [head.index(c) for c in cols]
        try:
            data[k] = np.array([[float(r[i]) for i in idx] for r in rows[1:]]).reshape(-1, len(cols))
        except (ValueError, IndexError):
            for n, r in enumerate(rows[1:], 2):
                try:
                    [float(r[i]) for i in idx]
                except (ValueError, IndexError):
                    raise DemoError(f"{path}: row {n} has a missing or non-numeric value in {cols}") from None
        if not np.isfinite(data[k]).all():
            raise DemoError(f"{path}: {cols} contain NaN or infinity")
    t = data["t"][:, 0]
    if len(t) < 3:
        raise DemoError(f"{path}: only {len(t)} rows")
    gap = np.diff(t)
    if (gap <= 0).any():
        raise DemoError(f"{path}: t must increase strictly, but does not at data row {int(np.argmax(gap <= 0)) + 2}")
    if gap.max() > max_gap:
        raise DemoError(f"{path}: gap of {gap.max():.3g} s after t = {t[gap.argmax()]:.3f} (limit {max_gap} s; is t in seconds?)")
    t = t - t[0]
    nrm = np.linalg.norm(data["quat"], axis=1, keepdims=True)
    if np.abs(nrm - 1).max() > 0.01:
        raise DemoError(f"{path}: qw,qx,qy,qz is not a unit quaternion (norm {nrm.min():.3g}..{nrm.max():.3g})")
    q = data["quat"] / nrm
    grid = np.arange(int(math.floor(t[-1] * RATE + 1e-6)) + 1) / RATE

    def locate(ts, at):
        i = np.clip(np.searchsorted(ts, at, "right") - 1, 0, len(ts) - 2)
        return i, np.clip((at - ts[i]) / (ts[i + 1] - ts[i]), 0, 1)[:, None]

    lin = lambda ts, x, at: (lambda i, u: x[i] + (x[i + 1] - x[i]) * u)(*locate(ts, at))
    sl = lambda ts, x, at: (lambda i, u: _slerp(x[i], x[i + 1], u))(*locate(ts, at))
    # Differentiate at the slower of the two rates: differences over less than 10 ms would only amplify noise.
    fast = np.median(gap) < 1 / RATE - 1e-6 and len(grid) >= 3
    kt, kp, kq = (grid, lin(t, data["pos"], grid), sl(t, q, grid)) if fast else (t, data["pos"], q)
    kv = lin(t, data["vel"], kt) if "vel" in data else _derivative(kt, kp, lambda a, b: b - a)
    kw = lin(t, data["omega"], kt) if "omega" in data else _derivative(kt, kq, _relative_rotvec)
    i, u = locate(kt, grid)
    h = (kt[i + 1] - kt[i])[:, None]
    pos = ((1 + 2 * u) * (1 - u) ** 2 * kp[i] + u * (1 - u) ** 2 * h * kv[i] + u * u * (3 - 2 * u) * kp[i + 1] + u * u * (u - 1) * h * kv[i + 1])
    hold = np.clip(np.searchsorted(t, grid + 1e-6, "right") - 1, 0, len(t) - 1)
    action = data["action"][hold] * np.array([1.0, *rate_gain])

    unknown = set(course) - {*COURSE, *OBSTACLES}
    if unknown or set(COURSE) - set(course):
        raise DemoError(f"{path}: the course needs {sorted(COURSE)} and may have {sorted(OBSTACLES)}; got {sorted(course)}")
    ob = {k: np.array([[math.nan] * w if r is None else r for r in course.get(k, [])] or np.zeros((0, w)), dtype=np.float64)
          for k, w in OBSTACLES.items()}
    info = dict(info or {}, csv=os.path.basename(path), csv_rate_hz=round(float(1 / np.median(gap)), 2))
    return validate(Demo(pos=pos, quat=sl(kt, kq, grid), vel=lin(kt, kv, grid), omega=lin(kt, kw, grid), action=action,
                         gate_pos=course["gate_pos"], gate_yaw=course["gate_yaw"], source=source, level=level, info=info, **ob), path)


# ------------------------------------------------------------------ observations
def course_from_env(env, i) -> dict:
    """Course fields of Demo for env i."""
    st = env.course.state
    slot = lambda x, on: torch.where(on[:, None], x, torch.full_like(x, math.nan)).cpu().numpy()
    return dict(
        gate_pos=st.gate_pos[i].cpu().numpy(), gate_yaw=st.gate_yaw[i].cpu().numpy(),
        cylinders=slot(torch.cat([st.cyl_xy[i], st.cyl_r[i, :, None], st.cyl_h[i, :, None]], 1), st.cyl_on[i]),
        boxes=slot(torch.cat([st.box_pos[i], st.box_half[i], st.box_yaw[i, :, None]], 1), st.box_on[i]))


def _write_course(env, demos):
    st, dev = env.course.state, env.device

    def slots(key, cap):
        x = np.full((len(demos), cap, OBSTACLES[key]), np.nan, dtype=np.float32)
        for i, d in enumerate(demos):
            x[i, : len(getattr(d, key))] = getattr(d, key)
        on = ~np.isnan(x[..., 0])
        return torch.from_numpy(np.nan_to_num(x)).to(dev), torch.from_numpy(on).to(dev)

    cyl, st.cyl_on = slots("cylinders", env.course.cfg.num_cyl)
    box, st.box_on = slots("boxes", env.course.cfg.num_box)
    st.cyl_xy, st.cyl_r, st.cyl_h = cyl[..., :2], cyl[..., 2], cyl[..., 3]
    st.box_pos, st.box_half, st.box_yaw = box[..., :3], box[..., 3:6], box[..., 6]
    for k in COURSE:
        setattr(st, k, torch.from_numpy(np.stack([getattr(d, k) for d in demos])).to(dev))


@dataclass
class Observations:
    """One flight as the teacher would have seen it, cut at the crash, miss or finish (the point where an episode ends)."""
    obs: torch.Tensor       # (L,obs_dim)
    priv: torch.Tensor      # (L,priv_dim)
    action: torch.Tensor    # (L,4)
    gates: int              # gates passed
    outcome: str            # "finished", "log ended" or the name of the crash/miss Reason

    @property
    def complete(self):     # both gates, no crash
        return self.gates == 2 and self.outcome in ("finished", "log ended")


@torch.no_grad()
def to_observations(demos: list[Demo], device="cpu", batch=256) -> list[Observations]:
    """Converts flights with RaceEnv.observe; see the module docstring for what has to be reconstructed."""
    res = []
    order = sorted(range(len(demos)), key=lambda i: len(demos[i]))      # similar lengths together, less padding
    for k in range(0, len(order), batch):
        res += _convert([demos[i] for i in order[k:k + batch]], device)
    back = [None] * len(demos)
    for i, r in zip(order, res):
        back[i] = r
    return back


def _convert(demos, device):
    n, T = len(demos), max(map(len, demos))
    env = RaceEnv(n, device, EnvCfg(push_prob=0.0), auto_reset=False)
    cfg, s, dev = env.cfg, env.sim, env.device
    _write_course(env, demos)
    pad = lambda k: torch.from_numpy(np.stack([np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)]) for x in (getattr(d, k) for d in demos)], 1)).to(dev)
    pos, quat, vel, omega, action = (pad(k) for k in STATE)             # (T,n,.)
    length = torch.tensor([len(d) for d in demos], device=dev)
    env.level = torch.tensor([0.0 if math.isnan(d.level) else d.level for d in demos], device=dev)
    s.reset(torch.ones(n, dtype=torch.bool, device=dev), pos[0], vel[0], quat[0], omega[0], randomize=0.0)
    env.hist = torch.zeros_like(env.hist)
    env.hist[:, :, 0] = s.hover_action()[:, None]
    live = torch.ones(n, dtype=torch.bool, device=dev)
    end, reason, finished = length.clone(), torch.zeros_like(length), torch.zeros_like(live)
    O, P = [], []
    for t in range(T):
        s.pos, s.quat, s.vel, s.omega = pos[t], quat[t], vel[t], omega[t]
        obs, priv = env.observe()
        O.append(obs)
        P.append(priv)
        if t + 1 == T:
            break
        s.step(action[t])                                               # only its motor, controller and battery state is kept
        out = env.course.check(torch.stack([pos[t], pos[t + 1]], 1), env.next_gate)
        live = live & (t + 1 < length)
        env.hist = torch.cat([action[t][:, None], env.hist[:, :-1]], 1)
        env.steps = env.steps + 1
        env.next_gate = env.next_gate + (out["passed"] & live).long()
        env.since_g2 = env.since_g2 + (env.next_gate == 2).long()
        fail = (out["crashed"] | out["missed"]) & live
        fin = (env.since_g2 >= cfg.finish_steps) & (vel[t + 1].norm(dim=1) < cfg.finish_speed) & (pos[t + 1][:, 2] > cfg.finish_alt) & live & ~fail
        reason = torch.where(fail, out["reason"], reason)
        finished = finished | fin
        end = torch.where(fail | fin, t + 1, end)
        live = live & ~fail & ~fin
    O, P = torch.stack(O, 1), torch.stack(P, 1)
    return [Observations(O[i, :e].clone(), P[i, :e].clone(), action[:e, i].clone(), g, "finished" if f else Reason(r).name if r else "log ended")
            for i, (e, g, r, f) in enumerate(zip(end.tolist(), env.next_gate.tolist(), reason.tolist(), finished.tolist()))]


def main():
    import argparse
    p = argparse.ArgumentParser(description="Convert a CSV flight log into a demo file")
    p.add_argument("csv")
    p.add_argument("course", help="JSON file: gate_pos, gate_yaw, cylinders, boxes")
    p.add_argument("out")
    p.add_argument("--source", choices=SOURCES, required=True)
    p.add_argument("--level", type=float, default=math.nan)
    p.add_argument("--rate-gain", type=float, nargs=3, default=(1, 1, 1), metavar=("ROLL", "PITCH", "YAW"))
    a = p.parse_args()
    with open(a.course) as f:
        course = json.load(f)
    try:
        d = from_csv(a.csv, course, a.source, a.level, rate_gain=a.rate_gain)
        save_demo(a.out, d)
    except DemoError as e:
        raise SystemExit(f"error: {e}")
    o = to_observations([d])[0]
    print(f"{a.out}: {len(d) / RATE:.2f} s, gates passed {o.gates}, {o.outcome}" + ("" if o.complete else "  (bc.py skips incomplete flights)"))


if __name__ == "__main__":
    main()
