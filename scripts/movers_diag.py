"""Why the movers set fails on STATIC obstacles (25 Dec 2026).

    python scripts/movers_diag.py CKPT [--seed 11] [--out results/elements/movers_diag.json]

1. Density: active cylinders / boxes per course and per gate in the movers set against everything2, hard and mgate (the moving ones
   separately).
2. For CKPT's failures on movers by hitting a cylinder or box: the obstacle's kind (moving / bobbing / static); whether the leg of the
   crash has a moving or bobbing obstacle (against the share of all legs flown that have one); the drone's distance from the leg's
   reference route at the crash (against the median over all live steps of all flights, the usual line); and the leg fraction.
"""
import argparse, json, os, platform, sys
from collections import Counter

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
from dronerl.refpath import polyline_dist
from dronerl.track import MovingTrackState, TrackCfg
import elem_eval
from elem_failures import clearances

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--out", default="results/elements/movers_diag.json")
a = p.parse_args()


def moving_slots(st):
    N, C = st.cyl_on.shape
    B = st.box_on.shape[1]
    if isinstance(st, MovingTrackState):
        cm = (st.cyl_mv[..., :2] != 0).any(-1) & st.cyl_on
        bm = ((st.box_mv[..., :2] != 0).any(-1) | (st.box_zmv[..., 0] != 0)) & st.box_on
    else:
        cm, bm = torch.zeros(N, C, dtype=torch.bool), torch.zeros(N, B, dtype=torch.bool)
    return cm, bm


def density(kind):
    st = elem_eval.load(kind)
    G = st.n_gates.float()
    cm, bm = moving_slots(st)
    nc, nb = st.cyl_on.sum(1).float(), st.box_on.sum(1).float()
    return dict(courses=len(G), gates=round(float(G.mean()), 2), cyl_per_course=round(float(nc.mean()), 2), box_per_course=round(float(nb.mean()), 2),
                obstacles_per_gate=round(float(((nc + nb) / G).mean()), 3), moving_per_course=round(float((cm.sum(1) + bm.sum(1)).float().mean()), 2))


dens = {k: density(k) for k in ("movers", "everything2", "mgate", "hard")}
print(json.dumps(dens, indent=1), flush=True)

pol = load_policy(a.ckpt, a.device)
st = elem_eval.load("movers")
ov = getattr(pol, "env_overrides", None)
if ov:
    ov["route_replan"] = 20
r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True,
                               params=getattr(pol, "params", None))
dt = env.cfg.dt
live = tr["live"]
T, N = live.shape
G = st.gate_yaw.shape[1]
cpl, bpl = st.cyl_on.shape[1] // G, st.box_on.shape[1] // G
cm, bm = moving_slots(st)
leg_mov = torch.zeros(N, G, dtype=torch.bool)
for j in range(cpl):
    leg_mov |= cm.view(N, G, cpl)[..., j]
for j in range(bpl):
    leg_mov |= bm.view(N, G, bpl)[..., j]
ref = env.course.ref.cpu() if getattr(env.course, "ref", None) is not None else None
gp = tr["gates_passed"].long()
# usual line: distance from the leg's route over all live steps (subsampled)
xt_all = []
for t in range(0, T, 5):
    idx = torch.nonzero(live[t])[:, 0]
    if len(idx) == 0 or ref is None:
        continue
    leg = gp[t, idx].clamp(max=G - 1)
    xt_all.append(polyline_dist(tr["pos"][t, idx, :2].cpu(), ref[idx, leg]))
xt_all = torch.cat(xt_all) if xt_all else torch.zeros(1)
legs_flown = torch.cat([leg_mov[i, :min(int(tr["gates"][i]) + 1, int(st.n_gates[i]))] for i in range(N)])
last = (live.long() * torch.arange(T)[:, None]).max(0).values
kinds, rows = Counter(), []
for i in torch.nonzero(~ok)[:, 0].tolist():
    rsn = Reason(int(tr["reason"][i])).name
    if rsn not in ("HIT_CYLINDER", "HIT_BOX"):
        continue
    te = int(last[i])
    t = (te + 1) * dt
    pos = tr["pos"][min(te + 1, T - 1), i]
    g = min(int(tr["gates"][i]), G - 1)
    dc, db, cmov, bmov, bbob = clearances(st, i, t, pos)
    cyl = rsn == "HIT_CYLINDER"
    d = dc if cyl else db
    j = int(d.argmin())
    kind = "moving" if (cmov[j] if cyl else bmov[j]) else ("bobbing" if (not cyl and bbob[j]) else "static")
    own_leg = (j // cpl) if cyl else (j // bpl)
    xt = float(polyline_dist(pos[None, :2].cpu(), ref[i:i + 1, g])[0]) if ref is not None else None
    prev = st.start_pos[i] if g == 0 else st.gate_pos[i, g - 1]
    frac = float(((pos[:2] - prev[:2]).norm() / (st.gate_pos[i, g, :2] - prev[:2]).norm().clamp(min=1e-3)).clamp(0, 1.5))
    rows.append(dict(course=i, obstacle=("cyl" if cyl else "box") + "|" + kind, leg=g, obstacle_leg=int(own_leg), leg_has_mover=bool(leg_mov[i, g]),
                     xt=round(xt, 2) if xt is not None else None, frac=round(frac, 2)))
    kinds[rows[-1]["obstacle"]] += 1
static = [w for w in rows if w["obstacle"].endswith("static")]
med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
out = dict(checkpoint=a.ckpt, seed=a.seed, machine=platform.node(), success=round(float(ok.float().mean()), 4), density=dens,
           obstacle_hits=dict(kinds), static_hits=len(static),
           static_on_leg_with_mover=round(sum(w["leg_has_mover"] for w in static) / max(len(static), 1), 3),
           legs_flown_with_mover=round(float(legs_flown.float().mean()), 3),
           static_obstacle_of_next_leg=round(sum(w["obstacle_leg"] != w["leg"] for w in static) / max(len(static), 1), 3),
           static_xt_median=med([w["xt"] for w in static if w["xt"] is not None]), all_steps_xt_median=round(float(xt_all.median()), 2),
           static_xt_over_1m=round(sum((w["xt"] or 0) > 1.0 for w in static) / max(len(static), 1), 3),
           all_steps_xt_over_1m=round(float((xt_all > 1.0).float().mean()), 3),
           static_frac_median=med([w["frac"] for w in static]), rows=rows)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
with open(a.out, "a") as fh:
    fh.write(json.dumps(out) + "\n")
