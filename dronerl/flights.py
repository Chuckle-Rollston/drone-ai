"""Recorded flights, demonstration format version 2: long courses flown in the simulator, with everything needed to rebuild them.

Version 1 (demos.py) describes a two-gate flight by its pose and stick commands, so the rest has to be reconstructed. A version 2 file
comes from the simulator itself (scripts/fly.py), so it also holds the complete simulator state of every sample and the exact course.
That makes three things exact: the observation a policy would have had (observations()), a training reset into any recorded state
(DemoStarts in demostarts.py) and a replay of the commands (replay()).

One .npz per flight, 100 Hz, SI units and frames as in version 1. T samples; sample t is the state before command t, which is then
held for one 10 ms step. G gates.

    version     int    2
    source      str    "human" or "policy"
    rate_hz     float  100
    level       float  domain randomisation the flight was flown with (0 = nominal quad, no wind)
    info        str    JSON: pilot settings, radio profile, course name, time scale, seed, ...
    pos quat vel omega action     (T,3) (T,4) (T,3) (T,3) (T,4)   as in version 1; action is what the simulator received
    start_pos   (3,)   start_yaw ()        the course, bit for bit as flown (courses.to_arrays): gates in order,
    gate_pos    (G,3)  gate_yaw (G,)       cylinders (2G,4) and boxes (G,7) per leg as in the course files, NaN rows = empty
    cylinders   (2G,4) boxes (G,7)
    marks       bool   rainbow gates
    optional course fields (courses.to_arrays; files without them load as before):
    gate_pitch gate_roll (G,)  tilted or flat gates, rad (a dive's flat gates: pitch -pi/2); absent = every gate upright
    leg_cyl leg_box int    obstacle slots per leg when not 2 and 1: cylinders (leg_cyl G,4), boxes (leg_box G,7)
    cyl_motion  (rows of cylinders, 4) box_motion (rows of boxes, 4)   moving obstacles: (a_x, a_y, w, phase) of
                       xy(t) = centre + a sin(w t + phase), t = steps * 0.01 s; the cylinders/boxes rows then hold the centre
    gate_motion (G,5)  sliding gates: (a_x, a_y, a_z, w, phase) of centre(t) = gate_pos + a sin(w t + phase); gate_pos holds the centre
    box_zmotion (rows of boxes, 3)   bobbing boxes: (a, w, phase) of z(t) = z + a sin(w t + phase); the boxes' z holds the centre
    numbers     bool   gates show their numbers (picture only)
    (slots per leg, motion and numbers as on the radio branch, worktree-agent-a5e3a593097417757)
    sim_state   (T,S)  QuadSim.get_state() before each command; its column names are in state_names
    state_names str    JSON list of [name, width] (QuadSim.state_layout())
    sim_params  (P,)   QuadSim.get_params(): the vehicle's constants for this flight
    hist        (T,4,4) RaceEnv.hist: the previous four commands, newest first (part of the observation)
    next_gate   (T,)   gates passed before sample t
    steps       (T,)   RaceEnv.steps (steps since the start)
    since_last  (T,)   RaceEnv.since_g2 (steps since the last gate)
    raw         (T,A)  the radio's axes as read, in [-1,1] (A = 8 for EdgeTX); zeros for policy flights
    wall        (T,)   s, wall-clock time of each sample since the flight started (slow motion stretches it; pauses add gaps)
    final_state (S,)   simulator state after the last command
    outcome     str    "success", "disarmed", "stopped", "timeout", "trimmed" (cut by scripts/trim_flight.py; info says where and
                       what the original outcome was) or a crash/miss reason (course.Reason name, e.g. HIT_GATE)
    gates       int    gates passed
    lap         float  s from start to the last gate, NaN unless every gate was passed
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from .demos import MIN_SAMPLES, RATE, SOURCES, DemoError, check_motion

VERSION = 2
STATE = dict(pos=3, quat=4, vel=3, omega=3, action=4)
COURSE = ("start_pos", "start_yaw", "gate_pos", "gate_yaw", "cylinders", "boxes", "marks")
PER_STEP = ("sim_state", "hist", "next_gate", "steps", "since_last", "raw", "wall")
SCALARS = ("version", "source", "rate_hz", "level", "info", "state_names", "outcome", "gates", "lap", "marks", "start_yaw")
KEYS = {*SCALARS, *STATE, *COURSE, *PER_STEP, "sim_params", "final_state"}
OPTIONAL = ("gate_pitch", "gate_roll", "leg_cyl", "leg_box", "cyl_motion", "box_motion", "gate_motion", "box_zmotion", "numbers")   # course fields, only when needed
OUTCOMES = ("success", "disarmed", "stopped", "timeout", "trimmed")


@dataclass
class Flight:
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    action: np.ndarray
    course: dict                 # courses.to_arrays() fields (name taken from info["course"])
    sim_state: np.ndarray
    state_names: list
    sim_params: np.ndarray
    hist: np.ndarray
    next_gate: np.ndarray
    steps: np.ndarray
    since_last: np.ndarray
    raw: np.ndarray
    wall: np.ndarray
    final_state: np.ndarray
    outcome: str
    gates: int
    lap: float
    source: str
    level: float = 0.0
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.pos)

    @property
    def n_gates(self):
        return len(self.course["gate_yaw"])

    @property
    def success(self):
        return self.outcome == "success"


def validate(f: Flight, name="flight") -> Flight:
    """Raises DemoError naming the first problem; returns the flight with float32 arrays."""
    def need(ok, msg):
        if not ok:
            raise DemoError(f"{name}: {msg}")

    need(f.source in SOURCES, f"source must be one of {SOURCES}, got {f.source!r}")
    need(isinstance(f.info, dict), "info must be a dict")
    T = len(f.pos)
    need(T >= MIN_SAMPLES, f"only {T} samples, need at least {MIN_SAMPLES}")
    out = {}
    for k, w in STATE.items():
        x = out[k] = np.asarray(getattr(f, k), dtype=np.float64)
        need(x.shape == (T, w), f"{k} has shape {x.shape}, expected ({T}, {w})")
        need(np.isfinite(x).all(), f"{k} contains NaN or infinity")
    widths = [w for _, w in f.state_names]
    S = sum(widths)
    need(f.sim_state.shape == (T, S), f"sim_state has shape {f.sim_state.shape}, expected ({T}, {S}) from state_names")
    need(f.final_state.shape == (S,), f"final_state has shape {f.final_state.shape}, expected ({S},)")
    need(f.hist.shape == (T, 4, 4), f"hist has shape {f.hist.shape}, expected ({T}, 4, 4)")
    for k in ("next_gate", "steps", "since_last", "wall"):
        need(np.shape(getattr(f, k)) == (T,), f"{k} has shape {np.shape(getattr(f, k))}, expected ({T},)")
    need(f.raw.ndim == 2 and len(f.raw) == T, f"raw has shape {f.raw.shape}, expected ({T}, axes)")
    # the separate pose columns are copies of the simulator state
    off = 0
    for k, w in f.state_names:
        if k in STATE:
            need(np.array_equal(np.asarray(f.sim_state[:, off:off + w], dtype=np.float32), np.asarray(getattr(f, k), dtype=np.float32)),
                 f"{k} differs from its columns in sim_state")
        off += w
    c, G = f.course, len(f.course["gate_yaw"])
    C, B = int(c.get("leg_cyl", 2)), int(c.get("leg_box", 1))
    need(np.shape(c["gate_pos"]) == (G, 3) and np.shape(c["cylinders"])[1:] == (4,) and np.shape(c["boxes"])[1:] == (7,)
         and len(c["cylinders"]) <= C * G and len(c["boxes"]) <= B * G, "course arrays have inconsistent shapes")
    for k in ("gate_pitch", "gate_roll"):
        if k in c:
            need(np.shape(c[k]) == (G,) and np.isfinite(c[k]).all(), f"{k} needs one finite value per gate")
    for k, rows in (("cyl_motion", "cylinders"), ("box_motion", "boxes")):
        if k in c:
            need(np.shape(c[k]) == (len(c[rows]), 4) and np.isfinite(c[k]).all(), f"{k} needs one finite row of 4 per row of {rows}")
    if "box_zmotion" in c:
        need(np.shape(c["box_zmotion"]) == (len(c["boxes"]), 3) and np.isfinite(c["box_zmotion"]).all(),
             "box_zmotion needs one finite row of 3 per row of boxes")
    if "gate_motion" in c:
        need(np.shape(c["gate_motion"]) == (G, 5) and np.isfinite(c["gate_motion"]).all(), "gate_motion needs one finite row of 5 per gate")
    need(0 <= f.gates <= G and int(np.max(f.next_gate)) <= f.gates, f"gates passed ({f.gates}) do not fit the course of {G} gates")
    need(f.outcome in OUTCOMES or f.outcome.isupper(), f"unknown outcome {f.outcome!r}")
    need(np.all(np.abs(out["action"]) <= 1 + 1e-6), "action must lie in [-1,1]")
    check_motion(out, need)
    return f


def save_flight(path, f: Flight):
    path = os.fspath(path)
    if not path.endswith(".npz"):
        raise DemoError(f"{path}: file name must end in .npz")
    validate(f, path)
    c = f.course
    arrays = dict(
        version=VERSION, source=f.source, rate_hz=RATE, level=float(f.level), info=json.dumps(f.info),
        state_names=json.dumps([[k, int(w)] for k, w in f.state_names]), outcome=f.outcome, gates=int(f.gates), lap=float(f.lap),
        marks=bool(c["marks"]), start_yaw=np.float32(c["start_yaw"]), start_pos=np.asarray(c["start_pos"], dtype=np.float32),
        gate_pos=np.asarray(c["gate_pos"], dtype=np.float32), gate_yaw=np.asarray(c["gate_yaw"], dtype=np.float32),
        cylinders=np.asarray(c["cylinders"], dtype=np.float32), boxes=np.asarray(c["boxes"], dtype=np.float32),
        sim_params=np.asarray(f.sim_params, dtype=np.float32), final_state=np.asarray(f.final_state, dtype=np.float32),
        sim_state=np.asarray(f.sim_state, dtype=np.float32), hist=np.asarray(f.hist, dtype=np.float32),
        next_gate=np.asarray(f.next_gate, dtype=np.int16), steps=np.asarray(f.steps, dtype=np.int32),
        since_last=np.asarray(f.since_last, dtype=np.int32), raw=np.asarray(f.raw, dtype=np.float32),
        wall=np.asarray(f.wall, dtype=np.float64), **{k: np.asarray(getattr(f, k), dtype=np.float32) for k in STATE})
    for k in OPTIONAL:
        if k in c:
            arrays[k] = (np.asarray(c[k], dtype=np.float32) if k.endswith(("motion", "pitch", "roll"))
                         else np.asarray(c[k], dtype=bool if k == "numbers" else np.int32))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path[:-4] + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def load_flight(path) -> Flight:
    path = os.fspath(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
    except FileNotFoundError:
        raise
    except Exception as e:
        raise DemoError(f"{path}: not a readable .npz file ({e})") from e
    if "version" in a and int(a["version"]) == 1:
        raise DemoError(f"{path}: a version 1 demo (two-gate course); read it with dronerl.demos.load_demo")
    if KEYS - set(a):
        raise DemoError(f"{path}: missing {sorted(KEYS - set(a))}")
    if set(a) - KEYS - set(OPTIONAL):
        raise DemoError(f"{path}: unknown keys {sorted(set(a) - KEYS - set(OPTIONAL))}")
    if int(a["version"]) != VERSION:
        raise DemoError(f"{path}: format version {a['version']}, this code reads version {VERSION}")
    if float(a["rate_hz"]) != RATE:
        raise DemoError(f"{path}: sampled at {a['rate_hz']} Hz, expected {RATE:g}")
    info = json.loads(str(a["info"]))
    course = dict(name=info.get("course", ""), marks=bool(a["marks"]), start_pos=a["start_pos"], start_yaw=np.float32(a["start_yaw"]),
                  gate_pos=a["gate_pos"], gate_yaw=a["gate_yaw"], cylinders=a["cylinders"], boxes=a["boxes"])
    for k in OPTIONAL:
        if k in a:
            course[k] = a[k] if k.endswith(("motion", "pitch", "roll")) else bool(a[k]) if k == "numbers" else int(a[k])
    f = Flight(**{k: a[k] for k in (*STATE, *PER_STEP, "sim_params", "final_state")}, course=course,
               state_names=[tuple(x) for x in json.loads(str(a["state_names"]))], outcome=str(a["outcome"]), gates=int(a["gates"]),
               lap=float(a["lap"]), source=str(a["source"]), level=float(a["level"]), info=info)
    return validate(f, path)


def load_flights(folder_or_files) -> tuple[list[str], list[Flight]]:
    """Every version 2 .npz in a folder and its subfolders except those starting with "_" (such as _discarded), sorted by path; or
    the given files. Raises DemoError listing every unusable file."""
    if isinstance(folder_or_files, (str, os.PathLike)) and os.path.isdir(folder_or_files):
        names = sorted(os.path.join(d, n) for d, sub, files in os.walk(folder_or_files) for n in files if n.endswith(".npz")
                       and not any(part.startswith("_") for part in os.path.relpath(d, folder_or_files).split(os.sep)))
    else:
        names = [folder_or_files] if isinstance(folder_or_files, (str, os.PathLike)) else list(folder_or_files)
    out, bad = [], []
    for n in names:
        try:
            out.append((n, load_flight(n)))
        except DemoError as e:
            bad.append(str(e))
    if bad:
        raise DemoError(f"{len(bad)} of {len(names)} files are unusable:\n  " + "\n  ".join(bad))
    if not out:
        raise DemoError(f"{folder_or_files}: no flights")
    return [n for n, _ in out], [f for _, f in out]


# ------------------------------------------------------------------ rebuilding
def make_env(flights: list[Flight], device="cpu", env_cfg=None, params=None, seed=0, cols=0, track_kw=None, legs=None):
    """RaceEnv with one env per flight on that flight's course (auto_reset off), padded to the widest course or cols gates.
    legs: (cylinder, box) obstacle slots per leg (courses.from_arrays; default the largest of the flights')."""
    from .courses import from_arrays
    from .env import EnvCfg, RaceEnv
    from .track import TrackCfg
    layout = from_arrays([f.course for f in flights], cols, legs)
    marks = {bool(f.course["marks"]) for f in flights}
    cfg = env_cfg or EnvCfg(push_prob=0.0)
    tcfg = TrackCfg(layout=layout, marks=marks.pop() if len(marks) == 1 else False, **(track_kw or {}))   # track_kw: e.g. ref_inflate
    return RaceEnv(len(flights), device, cfg, tcfg, params,
                   seed=seed, auto_reset=False)


def write_sample(env, rows, t):
    """Puts sample t of flight rows[k] into env k: simulator state and constants, command history and gate counters.
    Flights shorter than t+1 take their last sample."""
    dev, n = env.device, env.n
    pick = lambda f, key: getattr(f, key)[min(t, len(f) - 1)]
    tt = lambda xs, dtype=torch.float32: torch.as_tensor(np.stack(xs), dtype=dtype, device=dev)
    every = torch.ones(n, dtype=torch.bool, device=dev)
    env.sim.set_state(every, tt([pick(f, "sim_state") for f in rows]), tt([f.sim_params for f in rows]))
    env.hist = tt([pick(f, "hist") for f in rows])
    env.next_gate = tt([pick(f, "next_gate") for f in rows], torch.long)
    env.steps = tt([pick(f, "steps") for f in rows], torch.long)
    env.since_g2 = tt([pick(f, "since_last") for f in rows], torch.long)
    env.course.advance(env.steps * env.cfg.dt)          # moving obstacles: where they were at that sample (no-op for still ones)


@torch.no_grad()
def observations(flights: list[Flight], device="cpu", env_cfg=None, track_kw=None, legs=None):
    """(obs, priv) per flight, (T_i, dim) each, exactly as RaceEnv.observe() gave them while the flight was flown. The level column of
    the critic input is the flight's randomisation level."""
    env = make_env(flights, device, env_cfg, track_kw=track_kw, legs=legs)
    env.level = torch.tensor([f.level for f in flights], device=env.device)
    T = max(map(len, flights))
    O, P = [], []
    for t in range(T):
        write_sample(env, flights, t)
        o, p = env.observe()
        O.append(o)
        P.append(p)
    O, P = torch.stack(O, 1), torch.stack(P, 1)
    return [(O[i, :len(f)].clone(), P[i, :len(f)].clone()) for i, f in enumerate(flights)]


@torch.no_grad()
def replay(f: Flight, device="cpu", env_cfg=None, seed=0):
    """Flies the recorded commands again from the first sample. Returns positions (T+1,3) after each command, outcome, gates.
    Exact for a flight with randomisation level 0 (no noise); with noise only the first steps agree."""
    env = make_env([f], device, env_cfg, seed=seed)
    write_sample(env, [f], 0)
    env.level = torch.full((1,), float(f.level), device=env.device)
    pos, outcome = [env.sim.pos[0].cpu().numpy()], "stopped"
    from .course import Reason
    for t in range(len(f)):
        _, _, _, done, timeout, info = env.step(torch.as_tensor(f.action[t:t + 1], device=env.device))
        pos.append(env.sim.pos[0].cpu().numpy())
        if bool(done[0]):
            outcome = "success" if bool(info["success"][0]) else "timeout" if bool(timeout[0]) else Reason(int(info["reason"][0])).name
            break
    return np.stack(pos), outcome, int(env.next_gate[0])
