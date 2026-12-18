"""Training starts taken from recorded flights ("demo starts"), weighted towards the moments before gaps and gates.

The RL pilot never finds the line through a gap between obstacles: from the start of a course, going round is safer than anything
it tries by chance. Resetting a share of training episodes into states from human flights, on the same course, just before the
human went through a gap, lets it experience that line and what follows it (as in "Learning Montezuma's Revenge from a Single
Demonstration", Salimans and Chen 2018, and the "reset to demonstration states" of Nair et al. 2018).

What is copied (RaceEnv._demo_reset): the course layout, the rigid body, motors, rate controller and delayed commands
(QuadSim.DYNAMIC), the command history and the gate and step counters. Battery, wind, IMU errors and the vehicle's parameters stay
those of the ordinary training reset, so domain randomisation still applies from the first step.

Which samples, and how often:
  * a sample is usable if a gate is still ahead and, for a flight that crashed, it lies more than `doomed` seconds before the crash;
  * weight 1, plus `gap_weight` (4) if the drone goes through a gap within the next `horizon` seconds, plus `gate_weight` (0) if it passes a
    gate within that time. A gap is the space between two obstacles whose surfaces are at most `max_gap` metres apart (crossing
    the segment between their centres, below the top of the lower one) or under a floating box.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .courses import from_arrays


def _obstacles(c):
    """(centres (K,2), radii (K,), tops (K,), bottoms (K,)) of the active obstacles; boxes as their bounding circle."""
    cy = c["cylinders"][~np.isnan(c["cylinders"]).any(1)]
    bx = c["boxes"][~np.isnan(c["boxes"]).any(1)]
    xy = np.concatenate([cy[:, :2], bx[:, :2]])
    r = np.concatenate([cy[:, 2], np.hypot(bx[:, 3], bx[:, 4])])
    top = np.concatenate([cy[:, 3], bx[:, 2] + bx[:, 5]])
    bottom = np.concatenate([np.zeros(len(cy)), bx[:, 2] - bx[:, 5]])
    return xy.astype(np.float64), r.astype(np.float64), top.astype(np.float64), bottom.astype(np.float64)


def gap_crossings(pos, course, max_gap=4.0):
    """(T-1,) bool: between samples t and t+1 the path goes through a gap (see the module docstring). pos (T,3)."""
    pos = np.asarray(pos, dtype=np.float64)
    xy, r, top, bottom = _obstacles(course)
    a, b = pos[:-1], pos[1:]
    out = np.zeros(len(a), dtype=bool)

    def cross2(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    K = len(r)
    for i in range(K):
        for j in range(i + 1, K):
            if np.linalg.norm(xy[i] - xy[j]) - r[i] - r[j] > max_gap:
                continue
            p, q = xy[i], xy[j]
            e = q - p
            # segment a->b against segment p->q, in the plane
            s1, s2 = cross2(e, a[:, :2] - p), cross2(e, b[:, :2] - p)
            d = b[:, :2] - a[:, :2]
            t1, t2 = cross2(d, p - a[:, :2]), cross2(d, q - a[:, :2])
            hit = ((s1 < 0) != (s2 < 0)) & ((t1 < 0) != (t2 < 0))     # half-open: a sample on the line counts once
            z = 0.5 * (a[:, 2] + b[:, 2])
            # through the gap between them means below both tops and above both bottoms (a floating box can be flown under)
            out |= hit & (z < min(top[i], top[j])) & (z > max(bottom[i], bottom[j]))
    # under a floating box: inside its footprint, below its bottom
    bx = course["boxes"][~np.isnan(course["boxes"]).any(1)]
    for c in bx:
        if c[2] - c[5] < 0.05:
            continue
        cs, sn = math.cos(c[6]), math.sin(c[6])
        rel = b[:, :2] - c[:2]
        u, v = rel[:, 0] * cs + rel[:, 1] * sn, -rel[:, 0] * sn + rel[:, 1] * cs
        out |= (np.abs(u) < c[3]) & (np.abs(v) < c[4]) & (b[:, 2] < c[2] - c[5])
    return out


def start_weights(f, gap_weight=4.0, gate_weight=0.0, horizon=1.5, doomed=0.3, max_gap=4.0):
    """(T,) weight of each sample of flight f as a training start (0 = unusable)."""
    T, H = len(f), int(round(horizon * 100))
    path = np.concatenate([f.pos, np.asarray(f.final_state[:3])[None]])
    gap = gap_crossings(path, f.course, max_gap)                           # (T,): during command t
    passed = np.diff(np.concatenate([f.next_gate, [f.gates]])) > 0        # (T,): command t passes a gate
    def soon(ev):                                                          # an event at one of t .. t+H-1
        cs = np.concatenate([[0], np.cumsum(ev)])
        return cs[np.minimum(np.arange(T) + H, T)] - cs[:T] > 0
    w = 1.0 + gap_weight * soon(gap) + gate_weight * soon(passed)
    ok = np.asarray(f.next_gate) < f.n_gates
    if f.outcome not in ("success", "stopped", "disarmed", "timeout"):  # a crash or a miss: the last moments cannot be saved
        ok &= np.arange(T) < T - int(round(doomed * 100))
    return np.where(ok, w, 0.0)


class DemoStarts:
    """Recorded states ready for RaceEnv resets, on `device`. cols: gate columns of the env's Track state (Track.cols)."""

    def __init__(self, flights, device, cols, state_width, **weights):   # weights: start_weights() keywords
        if not flights:
            raise ValueError("no flights")
        G = max(f.n_gates for f in flights)
        if G > cols:
            raise ValueError(f"a flight has {G} gates but the training courses have {cols} columns; set TrackCfg.pad_gates >= {G}")
        for f in flights:
            if f.sim_state.shape[1] != state_width:
                raise ValueError(f"recorded simulator state has {f.sim_state.shape[1]} columns, this simulator {state_width}: "
                                 "different QuadParams latency range?")
        self.layout = type(L := from_arrays([f.course for f in flights], cols))(**{k: v.to(device) for k, v in vars(L).items()})
        w = [start_weights(f, **weights) for f in flights]
        keep = [np.nonzero(x > 0)[0] for x in w]
        cat = lambda key, dtype=torch.float32: torch.as_tensor(np.concatenate([np.asarray(getattr(f, key))[k] for f, k in zip(flights, keep)]),
                                                               dtype=dtype, device=device)
        self.state, self.hist = cat("sim_state"), cat("hist")
        self.next_gate, self.steps, self.since = cat("next_gate", torch.long), cat("steps", torch.long), cat("since_last", torch.long)
        self.flight = torch.as_tensor(np.concatenate([np.full(len(k), i) for i, k in enumerate(keep)]), dtype=torch.long, device=device)
        weight = np.concatenate([x[k] for x, k in zip(w, keep)])
        if not len(weight):
            raise ValueError("no usable sample in these flights")
        self.weight = torch.as_tensor(weight, dtype=torch.float32, device=device)
        self.cdf = torch.cumsum(torch.as_tensor(weight / weight.sum(), dtype=torch.float64), 0).to(torch.float32).to(device)
        self.share_gap = float((weight > 1 + 1e-6).mean())

    def __len__(self):
        return len(self.weight)

    def sample(self, n, gen):
        """(n,) sample indices drawn in proportion to their weights; no GPU sync."""
        u = torch.rand(n, generator=gen, device=self.cdf.device)
        return torch.searchsorted(self.cdf, u).clamp(max=len(self.cdf) - 1)
