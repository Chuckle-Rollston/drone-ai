"""Dive courses for live flying (scripts/fly.py --course dive | dive-practice): the fixed dive test set and a hand-made practice
course, as courses.to_arrays() dicts that keep the flat gates' pitch. CPU only.

    practice(h)        start, gate A 12 m ahead, the dive (gate 1 12 m further, three flat gates h apart, gate 5), an exit gate
                       12 m beyond gate 5; no obstacles. The geometry of coursegen._dive_build (dive_joint, dive_step, dive_heights).
    load_set(path)     the 512 courses of results/dive/dive.pt (TrackState fields as a dict) as a TrackState.
    set_course(st, k)  course k of that set, started `lead` metres before the dive's gate 1 on the course line, so a flight reaches
                       the dive within a few seconds. Gates already behind that point are left out, with their legs' obstacles
                       (the course then simply has fewer gates); obstacles within `clear` metres of the new start are switched off.
                       A course whose start is already within lead + 5 m of gate 1 (along the line) keeps its own start.
    ScriptedDive       stick input from the scripted DivePilot (dronerl/pilot.py; no learning) for headless checks of the pipeline.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .courses import to_arrays
from .track import TrackCfg, TrackState, dive_gates

SET_PATH = "results/dive/dive.pt"


def practice(h=2.0, lead=12.0, exit_leg=12.0, z_mid=3.5, cfg=None) -> dict:
    """The practice course as a to_arrays() dict: start -> gate A -> dive gates 1-5 (spacing h between the flat gates) -> exit gate,
    all heading +x, no obstacles. Gate 1's height comes from coursegen.dive_heights (the highest legal one for h = 2.0 m)."""
    from .coursegen import dive_heights, dive_joint, dive_step
    cfg = cfg or TrackCfg()
    z1, z5, ok = dive_heights(torch.tensor(z_mid), torch.tensor(float(h)), cfg)
    if not bool(ok):
        raise ValueError(f"a dive with spacing {h} m does not fit under the {cfg.bounds_hi[2]} m ceiling")
    z1, z5 = float(z1), float(z5)
    J, s = dive_joint(cfg), dive_step(cfg)
    x1 = 2 * lead
    gates = [(lead, 0.0, z1), (x1, 0.0, z1), (x1 + s, 0.0, z1 - J), (x1 + s, 0.0, z1 - J - h), (x1 + s, 0.0, z1 - J - 2 * h),
             (x1 + 2 * s, 0.0, z5), (x1 + 2 * s + exit_leg, 0.0, z5)]
    G = len(gates)
    pitch = [0.0, 0.0, -math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0, 0.0]
    z = lambda *sh: torch.zeros(1, *sh)
    st = TrackState(gate_pos=torch.tensor([gates]), gate_yaw=z(G), gate_pitch=torch.tensor([pitch]), gate_roll=z(G),
                    cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.1, cyl_h=z(2 * G) + 0.1, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool),
                    box_pos=z(G, 3), box_half=z(G, 3) + 0.1, box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool),
                    start_pos=torch.tensor([[0.0, 0.0, z1]]), start_yaw=z(), n_gates=torch.tensor([G]),
                    gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))
    return to_arrays(st, 0, name=f"dive_practice_{h:g}m")


def load_set(path=SET_PATH) -> TrackState:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return TrackState(**d["state"])


def dive_start(st: TrackState, k: int) -> int:
    """Column of gate 1 of the (first) dive of course k."""
    cols = torch.nonzero(dive_gates(st)[k]).flatten()
    if not len(cols):
        raise ValueError(f"course {k} has no dive")
    return int(cols[0])


def set_course(st: TrackState, k: int, lead=17.0, clear=3.0) -> dict:
    """Course k of the set as a to_arrays() dict, started `lead` metres (along the course line) before the dive's gate 1."""
    from .track import per_leg
    n, j1 = int(st.n_gates[k]), dive_start(st, k)
    C, B = per_leg(st)
    pts = torch.cat((st.start_pos[k:k + 1], st.gate_pos[k, :j1 + 1])).double()     # course line from the start to gate 1
    seg = (pts[1:] - pts[:-1]).norm(dim=1)
    name = f"dive_c{k:03d}"
    if float(seg.sum()) <= lead + 5.0:
        c = to_arrays(st, k, name=name)
        c["folder"] = "dive"
        return c
    back, m = lead, j1                       # walk back from gate 1: the new start lies on the leg that ends at gate m
    while back > float(seg[m]):
        back -= float(seg[m])
        m -= 1
    a, b = pts[m], pts[m + 1]                # leg m runs from a (start or gate m-1) to b (gate m)
    p = b + (a - b) * (back / float(seg[m]))
    d = b - a
    yaw = math.atan2(float(d[1]), float(d[0]))
    keep = torch.arange(st.gate_yaw.shape[1]) >= m
    cut = lambda x, per: x[k:k + 1, per * m:]
    cyl_on = cut(st.cyl_on, C) & ((cut(st.cyl_xy, C) - p[:2].float()).norm(dim=-1) > clear + cut(st.cyl_r, C))
    box_on = cut(st.box_on, B) & ((cut(st.box_pos, B)[..., :2] - p[:2].float()).norm(dim=-1)
                                  > clear + cut(st.box_half, B)[..., :2].norm(dim=-1))
    sub = TrackState(gate_pos=st.gate_pos[k:k + 1, keep], gate_yaw=st.gate_yaw[k:k + 1, keep], gate_pitch=st.gate_pitch[k:k + 1, keep],
                     gate_roll=st.gate_roll[k:k + 1, keep], cyl_xy=cut(st.cyl_xy, C), cyl_r=cut(st.cyl_r, C), cyl_h=cut(st.cyl_h, C),
                     cyl_on=cyl_on, box_pos=cut(st.box_pos, B), box_half=cut(st.box_half, B), box_yaw=cut(st.box_yaw, B), box_on=box_on,
                     start_pos=p.float()[None], start_yaw=torch.tensor([yaw], dtype=torch.float32), n_gates=torch.tensor([n - m]),
                     gate_last=st.gate_last[k:k + 1, keep])
    c = to_arrays(sub, 0, name=name)
    c["folder"] = "dive"
    return c


class ScriptedDive:
    """policy(env, obs) -> action from the scripted DivePilot, re-planned whenever a flight starts (env.steps back at 0). For
    live.PolicyPilot (fly.py --pilot dive): a stand-in for a person, flights recorded as source="policy"."""

    def __init__(self, v_max=10.0):
        from .pilot import DivePilot
        self.pilot, self.planned = DivePilot(v_max=v_max), False

    def __call__(self, env, obs):
        if not self.planned or int(env.steps[0]) == 0:
            self.pilot.reset(env)
            self.planned = True
        return self.pilot(env, obs)
