"""Tests for dronerl.course. Expected values come from hand geometry or from the independent
float64 numpy reference below (4 explicit boxes per gate, dense sampling), never from course.py itself."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronerl.course import Course, CourseCfg, Reason  # noqa: E402

CFG = CourseCfg()
R = 0.17
LIMIT = 0.76 - 0.17   # 0.59


XMAX = CourseCfg().bounds_hi[0]

def make(n=1, yaw1=0.0, yaw2=0.0, device="cpu"):
    """Course with gates at (8,0,2) and (22,0,2) and every obstacle off."""
    c = Course(n, device, CourseCfg(), seed=0)
    s = c.state
    s.gate_pos = torch.tensor([[8.0, 0, 2], [22.0, 0, 2]], device=device).expand(n, 2, 3).clone()
    s.gate_yaw = torch.tensor([yaw1, yaw2], device=device).expand(n, 2).clone()
    s.cyl_on = torch.zeros_like(s.cyl_on)
    s.box_on = torch.zeros_like(s.box_on)
    return c


def line(a, b, K=6):
    t = torch.linspace(0, 1, K)[:, None]
    return (torch.tensor(a, dtype=torch.float32) * (1 - t) + torch.tensor(b, dtype=torch.float32) * t)[None]


def run(c, path, g=0):
    o = c.check(path, torch.full((path.shape[0],), g, dtype=torch.long))
    r = (bool(o["passed"][0]), bool(o["missed"][0]), bool(o["crashed"][0]), int(o["reason"][0]))
    assert sum(r[:3]) <= 1
    return r


PASS, NOTHING = (True, False, False, 0), (False, False, False, 0)
MISSED, BACK = (False, True, False, Reason.MISSED_GATE), (False, True, False, Reason.BACKWARDS)


def crash(reason):
    return (False, False, True, int(reason))


# ------------------------------------------------------------------ gate pass
def test_centre_pass_each_gate():
    c = make()
    assert run(c, line((7.9, 0, 2), (8.1, 0, 2)), 0) == PASS
    assert run(c, line((21.9, 0, 2), (22.1, 0, 2)), 1) == PASS
    assert run(c, line((7.8, 0, 2), (7.95, 0, 2)), 0) == NOTHING
    assert run(c, line((8.05, 0, 2), (8.2, 0, 2)), 0) == NOTHING


@pytest.mark.parametrize("dy,dz", [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_margin(dy, dz):
    c = make()
    a, b = LIMIT - 0.003, LIMIT + 0.003
    assert run(c, line((7.9, a * dy, 2 + a * dz), (8.1, a * dy, 2 + a * dz))) == PASS
    assert run(c, line((7.9, b * dy, 2 + b * dz), (8.1, b * dy, 2 + b * dz))) == crash(Reason.HIT_GATE)


@pytest.mark.parametrize("g,x", [(0, 8.0), (1, 22.0)])
@pytest.mark.parametrize("dy,dz", [(0.86, 0), (-0.86, 0), (0, 0.86), (0, -0.86), (0.86, 0.86)])
def test_each_bar_both_gates(g, x, dy, dz):
    c = make()
    for K in (2, 6):
        for gg in (g, 1 - g, 2):   # frames are solid whichever gate is next
            assert run(c, line((x - .1, dy, 2 + dz), (x + .1, dy, 2 + dz), K), gg) == crash(Reason.HIT_GATE)


def test_bar_contact_distance():
    c = make()    # front face at 7.95, so contact at x = 7.78
    assert run(c, line((7.60, 0.86, 2), (7.775, 0.86, 2))) == NOTHING
    assert run(c, line((7.60, 0.86, 2), (7.785, 0.86, 2))) == crash(Reason.HIT_GATE)
    # outside of the frame: outer face |y| = 0.96, contact at 1.13
    assert run(c, line((7.9, 1.135, 2), (8.1, 1.135, 2))) == MISSED
    assert run(c, line((7.9, 1.125, 2), (8.1, 1.125, 2))) == crash(Reason.HIT_GATE)


def test_crash_beats_pass():
    c = make()
    s = c.state
    s.cyl_on[:, 0], s.cyl_xy[:, 0], s.cyl_r[:, 0], s.cyl_h[:, 0] = True, torch.tensor([8.5, 0.0]), 0.2, 5.0
    assert run(c, line((7.95, 0, 2), (8.2, 0, 2))) == crash(Reason.HIT_CYLINDER)
    s.cyl_on[:, 0] = False
    assert run(c, line((7.95, 0, 2), (8.2, 0, 2))) == PASS


@pytest.mark.parametrize("sgn", [1, -1])
def test_yawed_gate_diagonal(sgn):
    yaw = sgn * math.radians(30)
    c = make(yaw1=yaw)
    n, l = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])

    def seg(lat, ang, half=0.1):     # cross the gate plane at lateral offset lat, at ang from its normal
        p = np.array([8.0, 0.0]) + lat * l
        d = math.cos(ang) * n + math.sin(ang) * l
        return line((*(p - half * d), 2.0), (*(p + half * d), 2.0))
    for ang in (-0.5, 0.0, 0.5):
        assert run(c, seg(0.0, ang)) == PASS
        assert run(c, seg(0.61, ang)) == crash(Reason.HIT_GATE)
    assert run(c, seg(0.58, 0.0)) == PASS
    # World-x motion through the centre is a 30 degree diagonal.
    assert run(c, line((7.9, 0, 2), (8.1, 0, 2))) == PASS
    # Legal at the plane (0.5 < 0.59), but at 60 degrees the lateral offset has grown to 0.67 only 0.1 m later, where
    # the sphere still overlaps the bar (0.05 m behind its back face, 0.09 m sideways: 0.10 m away) -> crash.
    assert run(c, seg(0.5, math.radians(60), 0.25)) == crash(Reason.HIT_GATE)


# ------------------------------------------------------------------ misses and credit
def test_backwards():
    c = make()
    assert run(c, line((8.1, 0, 2), (7.9, 0, 2)), 0) == BACK
    assert run(c, line((22.1, 0, 2), (21.9, 0, 2)), 1) == BACK
    # back out of gate 1 after passing it: only once the sphere has cleared the front face, 0.05 + 0.17 = 0.22
    assert run(c, line((8.1, 0, 2), (7.9, 0, 2)), 1) == NOTHING
    assert run(c, line((7.9, 0, 2), (7.77, 0, 2)), 1) == BACK
    assert run(c, line((7.9, 0, 2), (7.77, 0, 2)), 2) == NOTHING


def test_miss_rule():
    c = make()
    for y, z in ((2, 2), (-2, 2), (0, 4), (2.9, 5)):
        assert run(c, line((7.9, y, z), (8.1, y, z))) == MISSED
    # Far to the side: not at the plane itself, but once 2 m behind it.
    assert run(c, line((7.9, 6, 2), (8.1, 6, 2))) == NOTHING
    assert run(c, line((9.9, 6, 2), (10.1, 6, 2))) == MISSED
    # Coming back to the front round the side is allowed.
    assert run(c, line((8.1, 6, 2), (7.9, 6, 2))) == NOTHING


def test_yawed_plane_gives_no_false_miss_on_approach():
    """Any track from the start area to gate 1 and on to gate 2 that detours by up to 2.5 m stays miss-free."""
    n = 4000
    c = Course(n, "cpu", CourseCfg(), seed=5)
    c.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    c.state.cyl_on[:] = False
    c.state.box_on[:] = False
    gen = torch.Generator().manual_seed(0)
    gp, gy = c.state.gate_pos, c.state.gate_yaw
    nrm = torch.stack((gy.cos(), gy.sin(), torch.zeros_like(gy)), -1)
    for leg in (0, 1):
        a = c.state.start_pos if leg == 0 else gp[:, 0] + 0.3 * nrm[:, 0]
        b = gp[:, leg] - 2.0 * nrm[:, leg]       # then straight in along the normal
        off = (torch.rand(n, generator=gen) * 2 - 1) * 2.5
        t = torch.linspace(0, 1, 101)[None, :, None]
        tr = a[:, None] * (1 - t) + b[:, None] * t
        tr[..., 1] += off[:, None] * torch.sin(math.pi * t[..., 0])
        tr[..., 1].clamp_(-7.5, 7.5)
        tr = torch.cat((tr, b[:, None] + (nrm[:, leg] * 2.2)[:, None] * torch.linspace(0.02, 1, 40)[None, :, None]), 1)
        g = torch.full((n,), leg)
        passes = torch.zeros(n, dtype=torch.long)
        missed = torch.zeros(n, dtype=torch.bool)
        for i in range(0, tr.shape[1] - 5, 5):
            o = c.check(tr[:, i:i + 6], g)
            missed |= o["missed"]
            passes += o["passed"]
            g = g + o["passed"].long()
        assert not missed.any()
        assert (passes == 1).all()


def test_gate2_before_gate1_no_credit():
    c = make()
    p = line((21.9, 0, 2), (22.1, 0, 2))
    assert run(c, p, 0) == MISSED          # far behind gate 1
    assert run(c, p, 2) == NOTHING
    assert run(c, line((7.9, 0, 2), (8.1, 0, 2)), 1) == NOTHING   # gate 1 again: no second credit


def test_hover_and_jitter_single_credit():
    c = make()
    gen = np.random.default_rng(0)
    for trial in range(20):
        x = 8 + np.concatenate(([-0.05], gen.choice([-0.02, -0.001, 0.0, 0.001, 0.02], 300)))
        x = np.repeat(x, 2)                # includes hovering exactly on the plane
        g, credits = 0, 0
        for i in range(0, len(x) - 5, 5):
            p = torch.tensor([[[v, 0.0, 2.0] for v in x[i:i + 6]]], dtype=torch.float32)
            r = run(c, p, g)
            assert not r[1] and not r[2]
            credits += r[0]
            g += r[0]
        assert credits == 1 and g == 1
    # Jitter beside the gate never gives credit.
    for x in ((7.99, 8.01), (8.0, 8.0), (8.01, 7.99)):
        assert not run(c, line((x[0], 1.5, 2), (x[1], 1.5, 2)))[0]
    # Within one step, backwards first and then forwards is not a pass; forwards then back is.
    mk = lambda xs: torch.tensor([[[v, 0.0, 2.0] for v in xs]])
    assert run(c, mk([8.02, 7.98, 8.02])) == BACK
    assert run(c, mk([7.98, 8.02, 7.98])) == PASS


# ------------------------------------------------------------------ collisions
def test_no_tunnelling():
    c = make()
    s = c.state
    s.cyl_on[:, 0], s.cyl_xy[:, 0], s.cyl_r[:, 0], s.cyl_h[:, 0] = True, torch.tensor([15.0, 0.0]), 0.15, 5.0
    for K in (2, 6):
        for L in (0.25, 1.0, 3.0):         # 25, 100 and 300 m/s over 10 ms
            for f in np.linspace(0.02, 0.98, 25):
                assert run(c, line((8 - f * L, 0.86, 2), (8 + (1 - f) * L, 0.86, 2), K)) == crash(Reason.HIT_GATE)
                assert run(c, line((15 - f * L, 0, 2), (15 + (1 - f) * L, 0, 2), K), 1) == crash(Reason.HIT_CYLINDER)
        # grazing: contact at lateral 0.32
        assert run(c, line((14.87, 0.318, 2), (15.12, 0.318, 2), K), 1) == crash(Reason.HIT_CYLINDER)
        assert run(c, line((14.87, 0.322, 2), (15.12, 0.322, 2), K), 1) == NOTHING
    s.cyl_on[:] = False
    assert run(c, line((14.9, 0, 2), (15.1, 0, 2)), 1) == NOTHING


def test_cylinder_top_box_and_off():
    c = make()
    s = c.state
    s.cyl_on[:, 1], s.cyl_xy[:, 1], s.cyl_r[:, 1], s.cyl_h[:, 1] = True, torch.tensor([15.0, 0.0]), 0.3, 2.0
    assert run(c, line((14.9, 0, 2.175), (15.1, 0, 2.175)), 1) == NOTHING
    assert run(c, line((14.9, 0, 2.165), (15.1, 0, 2.165)), 1) == crash(Reason.HIT_CYLINDER)
    s.cyl_on[:] = False
    s.box_on[:, 1] = True
    s.box_pos[:, 1] = torch.tensor([15.0, 0, 3])
    s.box_half[:, 1] = torch.tensor([0.2, 0.8, 0.5])
    s.box_yaw[:, 1] = math.pi / 2            # long side now along world x
    assert run(c, line((15.7, 0, 3), (15.75, 0, 3)), 1) == crash(Reason.HIT_BOX)
    assert run(c, line((15, 0.375, 3), (15.1, 0.375, 3)), 1) == NOTHING
    assert run(c, line((15, 0.365, 3), (15.1, 0.365, 3)), 1) == crash(Reason.HIT_BOX)
    assert run(c, line((15, 0, 2.32), (15.1, 0, 2.32)), 1) == NOTHING   # underneath a floating box
    s.box_on[:] = False
    assert run(c, line((14.9, 0, 3), (15.1, 0, 3)), 1) == NOTHING


def test_ground_bounds_nan():
    c = make()
    assert run(c, line((3, 0, 0.3), (3, 0, 0.16))) == crash(Reason.HIT_GROUND)
    assert run(c, line((3, 0, 0.3), (3, 0, 0.18))) == NOTHING
    for a, b in (((3, 7.7, 2), (3, 7.84, 2)), ((3, -7.7, 2), (3, -7.84, 2)), ((3, 0, 5.7), (3, 0, 5.84)),
                 ((-3.7, 0, 2), (-3.84, 0, 2))):
        assert run(c, line(a, b)) == crash(Reason.OUT_OF_BOUNDS)
    assert run(c, line((XMAX - 0.3, 0, 2), (XMAX - 0.16, 0, 2)), 2) == crash(Reason.OUT_OF_BOUNDS)
    assert run(c, torch.full((1, 6, 3), float("nan"))) == crash(Reason.OUT_OF_BOUNDS)


# ------------------------------------------------------------------ independent reference
def _rot(yaw):
    return np.array([[math.cos(yaw), math.sin(yaw), 0], [-math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])


def _box_dist(p, centre, half, yaw):
    q = np.abs((p - centre) @ _rot(yaw).T) - half
    return np.linalg.norm(np.maximum(q, 0), axis=-1)


def _reference(s, i, path, g):
    dense = np.concatenate([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(path[:-1], path[1:])])
    dist = {k: np.inf for k in range(1, 6)}
    for k in range(2):
        for cy, cz, hy, hz in ((0.86, 0, .1, .96), (-0.86, 0, .1, .96), (0, .86, .96, .1), (0, -.86, .96, .1)):
            ctr = s["gate_pos"][i, k] + np.array([0, cy, cz]) @ _rot(s["gate_yaw"][i, k])
            dist[1] = min(dist[1], _box_dist(dense, ctr, np.array([.05, hy, hz]), s["gate_yaw"][i, k]).min())
    for j in np.flatnonzero(s["cyl_on"][i]):
        rho = np.linalg.norm(dense[:, :2] - s["cyl_xy"][i, j], axis=1) - s["cyl_r"][i, j]
        dist[2] = min(dist[2], np.hypot(np.maximum(rho, 0), np.maximum(dense[:, 2] - s["cyl_h"][i, j], 0)).min())
    for j in np.flatnonzero(s["box_on"][i]):
        dist[3] = min(dist[3], _box_dist(dense, s["box_pos"][i, j], s["box_half"][i, j], s["box_yaw"][i, j]).min())
    dist[4] = dense[:, 2].min()
    dist[5] = min((dense[:, :2] - [-4, -8]).min(), (np.array([XMAX, 8, 6]) - dense).min())
    margin = min(abs(d - R) for d in dist.values())
    for k in range(1, 6):
        if dist[k] <= R:
            return k, False, margin
    if g == 2:
        return 0, False, margin
    L = (path - s["gate_pos"][i, g]) @ _rot(s["gate_yaw"][i, g]).T
    for a, b in zip(L[:-1], L[1:]):
        if (a[0] < 0) != (b[0] < 0):
            y, z = (a + (b - a) * (a[0] / (a[0] - b[0])))[1:]
            if a[0] < 0:
                margin = min(margin, abs(max(abs(y), abs(z)) - LIMIT), abs(abs(y) - 3.0))
                if max(abs(y), abs(z)) < LIMIT:
                    return 0, True, margin
                if abs(y) < 3.0:
                    return 6, False, margin
            elif max(abs(y), abs(z)) < 0.76:
                return 7, False, margin
    margin = min(margin, abs(L[:, 0].max() - 2.0))
    if L[:, 0].max() > 2.0:
        return 6, False, margin
    if g == 1:
        L = (path - s["gate_pos"][i, 0]) @ _rot(s["gate_yaw"][i, 0]).T + np.array([0.22, 0, 0])
        for a, b in zip(L[:-1], L[1:]):
            if a[0] >= 0 > b[0]:
                y, z = (a + (b - a) * (a[0] / (a[0] - b[0])))[1:]
                if max(abs(y), abs(z)) < 0.76:
                    return 7, False, margin
    return 0, False, margin


def _np(state):
    return {k: v.cpu().numpy().astype(np.float64) if v.is_floating_point() else v.cpu().numpy()
            for k, v in vars(state).items()}


def test_fuzz_against_reference():
    n, rng = 6000, np.random.default_rng(1)
    c = Course(n, "cpu", CourseCfg(), seed=2)
    c.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    s = _np(c.state)
    # Curved 5-segment steps of up to 25 cm aimed near gates and obstacles.
    kind = rng.integers(0, 4, n)
    centre = np.where((kind < 2)[:, None], s["gate_pos"][np.arange(n), kind % 2],
                      np.where((kind == 2)[:, None], np.c_[s["cyl_xy"][:, 0], s["cyl_h"][:, 0] - 0.3], s["box_pos"][:, 0]))
    spread = np.where((kind < 2)[:, None], [0.25, 1.3, 1.1], 0.9)
    vel = rng.normal(size=(n, 3)) * [1, 0.5, 0.3]
    vel *= (rng.uniform(0, 0.05, n) / np.linalg.norm(vel, axis=1))[:, None]
    start = centre + rng.uniform(-1, 1, (n, 3)) * spread
    aimed = (kind < 2) & (rng.random(n) < 0.5)      # half of the gate cases fly forwards through the gate area
    start[aimed] = (centre + np.c_[rng.uniform(-0.15, 0, n), rng.uniform(-0.8, 0.8, (n, 2))])[aimed]
    vel[aimed] = np.c_[rng.uniform(0.02, 0.05, n), rng.uniform(-0.02, 0.02, (n, 2))][aimed]
    back = aimed & (rng.random(n) < 0.2)            # and some of those the wrong way
    start[back, 0] += 0.15
    vel[back] *= -1
    steps = vel[:, None] + rng.normal(size=(n, 5, 3)) * 0.004
    path = start[:, None] + np.concatenate((np.zeros((n, 1, 3)), steps.cumsum(1)), 1)
    path = path.astype(np.float32)
    g = np.where(rng.random(n) < 0.75, kind % 2, rng.integers(0, 3, n))
    o = {k: v.numpy() for k, v in c.check(torch.tensor(path), torch.tensor(g)).items()}
    seen, skipped = np.zeros(8, int), 0
    for i in range(n):
        code, ok, margin = _reference(s, i, path[i].astype(np.float64), g[i])
        if margin < 5e-4:         # within the documented 0.3 mm sweep resolution plus float32
            skipped += 1
            continue
        assert (o["reason"][i], o["passed"][i]) == (code, ok), (i, kind[i], g[i])
        assert o["crashed"][i] == (1 <= code <= 5) and o["missed"][i] == (code >= 6)
        seen[code] += 1
    assert skipped < 0.02 * n
    assert (seen[[0, 1, 2, 3, 6, 7]] > 30).all(), seen
    assert o["passed"].sum() > 100


# ------------------------------------------------------------------ obstacle observations
def _surface(s, i, j, m=700):
    """Dense surface samples of obstacle j (cylinders first) in world coordinates, and the sample spacing."""
    C = s["cyl_r"].shape[1]
    if j < C:
        r, h, xy = s["cyl_r"][i, j], s["cyl_h"][i, j], s["cyl_xy"][i, j]
        th, z = np.meshgrid(np.linspace(0, 2 * np.pi, 300), np.linspace(0, h, 600))
        side = np.stack((r * np.cos(th), r * np.sin(th), z), -1).reshape(-1, 3)
        th, q = np.meshgrid(np.linspace(0, 2 * np.pi, 300), np.linspace(0, r, 60))
        top = np.stack((q * np.cos(th), q * np.sin(th), np.full_like(q, h)), -1).reshape(-1, 3)
        return np.concatenate((side, top)) + [*xy, 0], h / 600 + 2 * np.pi * r / 300
    half = s["box_half"][i, j - C]
    u, v = [x.ravel() for x in np.meshgrid(np.linspace(-1, 1, 250), np.linspace(-1, 1, 250))]
    faces = []
    for ax in range(3):
        for sg in (-1, 1):
            f = np.zeros((u.size, 3))
            f[:, ax], f[:, (ax + 1) % 3], f[:, (ax + 2) % 3] = sg, u, v
            faces.append(f * half)
    return np.concatenate(faces) @ _rot(s["box_yaw"][i, j - C]) + s["box_pos"][i, j - C], 4 * half.max() / 250


def test_obstacle_obs_brute_force():
    n, rng = 60, np.random.default_rng(3)
    c = Course(n, "cpu", CourseCfg(), seed=4)
    c.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    c.state.cyl_on[:] = True
    c.state.box_on[:] = True
    s = _np(c.state)
    ins = 0
    for j in range(6):
        ctr = np.c_[s["cyl_xy"][:, j], s["cyl_h"][:, j] * rng.uniform(0.3, 1.0, n)] if j < 4 else s["box_pos"][:, j - 4]
        size = np.where(np.arange(n) % 2 == 0, 0.25, 1.5)[:, None]
        pos = (ctr + rng.uniform(-1, 1, (n, 3)) * size).astype(np.float32)
        pos[:, 2] = np.maximum(pos[:, 2], 0.0)
        obs = c.obstacle_obs(torch.tensor(pos)).numpy()
        assert obs.shape == (n, 6, 4)
        for i in range(n):
            pts, h = _surface(s, i, j)
            d = np.linalg.norm(pts - pos[i], axis=1)
            if j < 4:
                inside = np.hypot(*(pos[i, :2] - s["cyl_xy"][i, j])) < s["cyl_r"][i, j] and pos[i, 2] < s["cyl_h"][i, j]
            else:
                q = (pos[i] - s["box_pos"][i, j - 4]) @ _rot(s["box_yaw"][i, j - 4]).T
                inside = bool((np.abs(q) < s["box_half"][i, j - 4]).all())
            ins += inside
            vec, sd = obs[i, j, :3], obs[i, j, 3]
            assert (sd < 0) == inside
            # true distance <= sampled distance <= true distance + spacing
            assert d.min() - h <= abs(sd) <= d.min() + 1e-4
            assert abs(np.linalg.norm(vec) - abs(sd)) < 1e-4
            # the reported point lies on the surface
            assert np.linalg.norm(pts - (pos[i] + vec), axis=1).min() <= h
    assert ins > 30


def test_obstacle_obs_off_and_axis():
    c = make()
    assert (c.obstacle_obs(torch.zeros(1, 3)) == torch.tensor([50.0, 0, 0, 50])).all()
    s = c.state
    s.cyl_on[:, 0], s.cyl_xy[:, 0], s.cyl_r[:, 0], s.cyl_h[:, 0] = True, torch.tensor([5.0, 1.0]), 0.3, 4.0
    o = c.obstacle_obs(torch.tensor([[5.0, 1.0, 1.0]]))[0, 0]      # exactly on the axis
    assert torch.isfinite(o).all() and abs(o[3] + 0.3) < 1e-6 and abs(o[:3].norm() - 0.3) < 1e-6


# ------------------------------------------------------------------ layouts
def _seg_dist(p, a, b):
    """Distance from points p (...,2) to segments a-b."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1)


@pytest.mark.parametrize("diff", [0.0, 0.5, 1.0])
def test_layout_validity(diff):
    n = 20000
    c = Course(n, "cpu", CourseCfg(), seed=11)
    c.reset(torch.ones(n, dtype=torch.bool), torch.full((n,), diff))
    s = _np(c.state)
    gp, gy, st = s["gate_pos"], s["gate_yaw"], s["start_pos"]
    e = 1e-4
    # ranges
    assert (np.abs(st[:, :2]) <= 0.5).all() and (st[:, 2] >= 1 - e).all() and (st[:, 2] <= 1.5 + e).all()
    assert (np.abs(s["start_yaw"]) < 0.2).all()
    assert (np.abs(gp[..., 0] - [8, 22]) <= 1.5 + e).all()
    assert (np.abs(gp[..., 1]) <= np.array([2, 4]) + e).all()
    assert (gp[..., 2] >= 1.1 - e).all() and (gp[..., 2] <= 3.0 + e).all()
    assert (np.abs(gy) <= math.radians(30) + e).all()
    if diff == 0:
        assert np.ptp(gp.reshape(n, -1), axis=0).max() < 0.7 and np.abs(gy).max() < 0.06
    if diff == 1:    # the whole range is used
        assert np.ptp(gp[:, 1, 1]) > 7.8 and np.ptp(gp[:, 0, 2]) > 1.85 and np.ptp(gy[:, 0]) > 1.0
    assert (s["cyl_r"] >= 0.15).all() and (s["cyl_r"] <= 0.4 + e).all()
    assert (s["cyl_h"] >= 2).all() and (s["cyl_h"] <= 6 + e).all()
    bottom = s["box_pos"][..., 2] - s["box_half"][..., 2]
    assert ((np.abs(bottom) < e) | (bottom >= 1.2)).all()
    assert 0.4 < (bottom > 1).mean() < 0.6

    xy = np.concatenate((s["cyl_xy"], s["box_pos"][..., :2]), 1)
    rad = np.concatenate((s["cyl_r"], np.hypot(s["box_half"][..., 0], s["box_half"][..., 1])), 1)
    on = np.concatenate((s["cyl_on"], s["box_on"]), 1)
    # start clearance, and free way past on both sides (walls)
    assert (np.linalg.norm(xy - st[:, None, :2], axis=-1) - rad >= 2.0 - e)[on].all()
    assert (8 - np.abs(xy[..., 1]) - rad >= 1.2 - e)[on].all()
    # gate corridors: nothing within 0.96 + margin of the normal through the gate for 2 m each way; gap to frame
    for k in range(2):
        nrm = np.stack((np.cos(gy[:, k]), np.sin(gy[:, k])), -1)
        ctr = gp[:, k, :2]
        d = _seg_dist(xy, (ctr - 2 * nrm)[:, None], (ctr + 2 * nrm)[:, None])
        assert (d - rad >= 1.2 - e)[on].all()
        assert (np.linalg.norm(xy - ctr[:, None], axis=-1) - rad >= 0.96 + 1.2 - e)[on].all()
    # Pairwise gaps. With the wall and frame gaps this proves a >= 1.2 m wide route: discs inflated by 0.6 m are
    # disjoint and do not touch the walls, so the free space stays connected.
    for i in range(6):
        for j in range(i):
            both = on[:, i] & on[:, j]
            assert (np.linalg.norm(xy[:, i] - xy[:, j], axis=-1) - rad[:, i] - rad[:, j] >= 1.2 - e)[both].all()

    cnt = on.sum(1)
    if diff == 0:
        assert cnt.max() == 0
    elif diff == 0.5:
        assert 2.3 < cnt.mean() <= 3.0 and cnt.max() == 3
    else:
        assert cnt.mean() > 4.5 and cnt.max() == 6

    # How often the drone (as a sphere) cannot fly the straight line between the gate centres.
    blocked = np.zeros(n, bool)
    for t in np.linspace(0, 1, 400):
        p = gp[:, 0] * (1 - t) + gp[:, 1] * t
        rho = np.linalg.norm(p[:, None, :2] - s["cyl_xy"], axis=-1) - s["cyl_r"]
        dz = p[:, None, 2] - s["cyl_h"]
        blocked |= ((np.hypot(np.maximum(rho, 0), np.maximum(dz, 0)) < R) & s["cyl_on"]).any(1)
        rel = p[:, None] - s["box_pos"]
        cy, sy = np.cos(s["box_yaw"]), np.sin(s["box_yaw"])
        loc = np.stack((rel[..., 0] * cy + rel[..., 1] * sy, rel[..., 1] * cy - rel[..., 0] * sy, rel[..., 2]), -1)
        q = np.maximum(np.abs(loc) - s["box_half"], 0)
        blocked |= ((np.linalg.norm(q, axis=-1) < R) & s["box_on"]).any(1)
    between = (xy[..., 0] > gp[:, None, 0, 0]) & on
    print(f"\ndifficulty {diff}: obstacles {cnt.mean():.2f} (all six {np.mean(cnt == 6):.1%}), "
          f"between gates {between.sum(1).mean():.2f}, line blocked {blocked.mean():.1%}")
    if diff == 1:
        assert 0.40 <= blocked.mean() <= 0.70
        assert between.sum() > 0.5 * on.sum()


def test_masked_reset_isolation():
    n = 512
    c = Course(n, "cpu", CourseCfg(), seed=0)
    c.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    ref = c.state
    before = {k: v.clone() for k, v in vars(c.state).items()}
    mask = torch.arange(n) % 3 == 0
    c.reset(mask, torch.ones(n))
    assert c.state is ref
    for k, v in vars(c.state).items():
        assert v.shape == before[k].shape and v.dtype == before[k].dtype
        assert torch.equal(v[~mask], before[k][~mask]), k
    assert (c.state.gate_pos[mask] != before["gate_pos"][mask]).all()
    # per-env difficulty
    d = (torch.arange(n) % 2).float()
    c.reset(torch.ones(n, dtype=torch.bool), d)
    cnt = c.state.cyl_on.sum(1) + c.state.box_on.sum(1)
    assert (cnt[d == 0] == 0).all() and (cnt[d == 1] > 0).all()


def test_shapes_and_seed():
    a, b, c = (Course(7, "cpu", CourseCfg(), seed=s) for s in (1, 1, 2))
    s = a.state
    shapes = dict(gate_pos=(7, 2, 3), gate_yaw=(7, 2), cyl_xy=(7, 4, 2), cyl_r=(7, 4), cyl_h=(7, 4), cyl_on=(7, 4),
                  box_pos=(7, 2, 3), box_half=(7, 2, 3), box_yaw=(7, 2), box_on=(7, 2), start_pos=(7, 3), start_yaw=(7,),
                  gate_pitch=(7, 2), gate_roll=(7, 2))
    assert {k: tuple(v.shape) for k, v in vars(s).items()} == shapes
    assert torch.equal(s.gate_pos, b.state.gate_pos) and not torch.equal(s.gate_pos, c.state.gate_pos)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    n = 4096
    m = Course(n, "mps", CourseCfg(), seed=3)
    m.reset(torch.ones(n, dtype=torch.bool, device="mps"), torch.ones(n, device="mps"))
    c = Course(n, "cpu", CourseCfg())
    for k, v in vars(m.state).items():
        setattr(c.state, k, v.cpu())
    gen = torch.Generator().manual_seed(0)
    g = torch.randint(0, 3, (n,), generator=gen)
    base = c.state.gate_pos[torch.arange(n), g.clamp(max=1)] + (torch.rand(n, 3, generator=gen) * 2 - 1) * torch.tensor([.2, 1.5, 1.])
    path = base[:, None] + torch.linspace(-.1, .1, 6)[None, :, None] * torch.tensor([1., .3, .1])
    a, b = c.check(path, g), m.check(path.to("mps"), g.to("mps"))
    for k in a:
        assert (a[k] != b[k].cpu()).sum() <= 2, k     # float32 rounding at exact limits only
    assert torch.allclose(c.obstacle_obs(base), m.obstacle_obs(base.to("mps")).cpu(), atol=1e-4)
