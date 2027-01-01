"""Are moving-obstacle legs flyable? (26 Dec 2026, coordinator.) Kinematic clear-window test on a movers set (movers_hard by default):
for each leg (straight line from the previous gate centre, or the start, to the gate centre, sampled every 0.25 m) and each start
time t0 in 0-20 s (step 0.05 s), the drone flies the line at constant speed v; the leg is flyable if for some t0 every sample point is
clear (drone radius 0.17 m) of every MOVING obstacle at the time the drone is there (cylinders: plan motion, ground to their height;
boxes: plan motion and bobbing, yawed). Static obstacles are ignored (the route goes round them; the policies fly that route). Waiting
before a leg is allowed, so this is a generous bound: "infeasible" legs are blocked at every timing.

    python scripts/movers_feasibility.py [--set movers_hard] [--speeds 8 12] [--out results/elements/movers_feasibility.jsonl]
"""
import argparse, json, platform, sys, os

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.track import motion_at, zmotion_at
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--set", default="movers_hard")
p.add_argument("--speeds", type=float, nargs="+", default=[8.0, 12.0])
p.add_argument("--horizon", type=float, default=20.0)
p.add_argument("--dt", type=float, default=0.05)
p.add_argument("--out", default="results/elements/movers_feasibility.jsonl")
a = p.parse_args()
R = 0.17
SPEED = [0.0, 1.0, 1.5, 2.0, 99.0]


def blocked_leg(P0, P1, v, cyl, box, T0):
    """P0, P1 (3,); returns (T,) bool: start time t0 blocked (some sample point hits a moving obstacle)."""
    L = float((P1 - P0).norm())
    m = max(2, int(L / 0.25) + 1)
    s = torch.linspace(0, 1, m, dtype=torch.float64)
    pts = P0[None] + s[:, None] * (P1 - P0)[None]                          # (m,3)
    t = T0[:, None] + (s * L / v)[None]                                    # (T,m)
    hit = torch.zeros(t.shape, dtype=torch.bool)
    if cyl is not None:
        c, mv, r, h = cyl
        xy, _ = motion_at(c[None, None], mv[None, None], t[..., None])     # (T,m,K,2)
        d = (pts[None, :, None, :2] - xy).norm(dim=-1)
        hit |= ((d < r + R) & (pts[None, :, None, 2] < h + R)).any(-1)
    if box is not None:
        c, mv, cz, zmv, half, yaw = box
        xy, _ = motion_at(c[None, None], mv[None, None], t[..., None])
        z, _ = zmotion_at(cz[None, None], zmv[None, None], t[..., None])
        dx, dy = pts[None, :, None, 0] - xy[..., 0], pts[None, :, None, 1] - xy[..., 1]
        cs, sn = yaw.cos(), yaw.sin()
        u, w = cs * dx + sn * dy, -sn * dx + cs * dy
        dz = pts[None, :, None, 2] - z
        hit |= ((u.abs() < half[:, 0] + R) & (w.abs() < half[:, 1] + R) & (dz.abs() < half[:, 2] + R)).any(-1)
    return hit.any(1)


st = elem_eval.load(a.set)
N = len(st.n_gates)
T0 = torch.arange(0, a.horizon, a.dt, dtype=torch.float64)
d = lambda x: x.double()
for v in a.speeds:
    legs = legs_blocked_any = infeasible = 0
    by_speed = {f"{SPEED[j]:g}-{SPEED[j + 1]:g}": [0, 0] for j in range(len(SPEED) - 1)}     # [legs touched, infeasible]
    bad_courses = 0
    for i in range(N):
        n = int(st.n_gates[i])
        cm = st.cyl_on[i] & (st.cyl_mv[i, :, :2].abs().sum(-1) > 0)
        bm = st.box_on[i] & ((st.box_mv[i, :, :2].abs().sum(-1) > 0) | (st.box_zmv[i, :, 0] != 0))
        cyl = (d(st.cyl_c[i][cm]), d(st.cyl_mv[i][cm]), d(st.cyl_r[i][cm]), d(st.cyl_h[i][cm])) if bool(cm.any()) else None
        # boxes without plan motion keep their xy (motion_at with zero amplitude); without bobbing keep their z (zmv amplitude 0)
        bz = torch.where(st.box_zmv[i, :, 0] != 0, st.box_cz[i], st.box_pos[i, :, 2])
        box = (d(st.box_c[i][bm]), d(st.box_mv[i][bm]), d(bz[bm]), d(st.box_zmv[i][bm]), d(st.box_half[i][bm]), d(st.box_yaw[i][bm])) if bool(bm.any()) else None
        if cyl is None and box is None:
            continue
        pk = torch.cat(([(d(st.cyl_mv[i][cm][:, :2]).norm(dim=-1) * d(st.cyl_mv[i][cm][:, 2]).abs())] if cyl is not None else [])
                       + ([(d(st.box_mv[i][bm][:, :2]).norm(dim=-1) * d(st.box_mv[i][bm][:, 2]).abs()).maximum(d(st.box_zmv[i][bm][:, 0]).abs() * d(st.box_zmv[i][bm][:, 1]).abs())] if box is not None else []))
        vmax = float(pk.max())
        course_bad = False
        prev = d(st.start_pos[i])
        for k in range(n):
            g = d(st.gate_pos[i, k]) if st.gate_c is None else d(st.gate_c[i, k])
            blk = blocked_leg(prev, g, v, cyl, box, T0)
            legs += 1
            if bool(blk.any()):
                legs_blocked_any += 1
                key = next(kk for j, kk in enumerate(by_speed) if SPEED[j] <= vmax < SPEED[j + 1])
                by_speed[key][0] += 1
                if bool(blk.all()):
                    infeasible += 1
                    by_speed[key][1] += 1
                    course_bad = True
            prev = g
        bad_courses += course_bad
    res = dict(set=a.set, speed=v, machine=platform.node(), courses=N, legs=legs, legs_crossed_by_movers=legs_blocked_any,
               legs_infeasible=infeasible, infeasible_share_of_legs=round(infeasible / max(legs, 1), 4),
               courses_with_an_infeasible_leg=bad_courses, course_share=round(bad_courses / N, 4),
               crossed_legs_by_course_peak_mover_speed={k: dict(legs=x[0], infeasible=x[1]) for k, x in by_speed.items()})
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(res) + "\n")
