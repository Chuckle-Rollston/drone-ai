"""Why horizontal gates fail (25 Dec 2026): per reached horizontal gate of the hgate2 set, flown by a checkpoint.

    python scripts/hgate_diag.py CKPT [--seed 11] [--out results/elements/hgate_diag.jsonl]

Reached = the flight passed the gate before it. For each reached gate: passed or not and the end reason; speed when the drone was
6 / 3 / 1.5 m (plan) from the gate centre (feasible pass speed sqrt(3 g r), r the gate's rise, 6.7-8.5 m/s); the climb angle of the
velocity (atan2(v along pass dir, plan speed); 90 deg = vertical) at 1.5 m and its maximum within 3 m; the body's pitch-up there
(angle of body x above the horizon, max within 3 m); for failures the drone's last position in the gate frame (along the pass
direction, |offset in the opening plane|) and its plan distance from the centre.
"""
import argparse, json, math, os, platform, sys
from collections import Counter

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.course import Reason, gate_axes
from dronerl.coursegen import hgate_geometry
from dronerl.evaluate import evaluate
from dronerl.mathutils import quat_to_mat
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, hgates
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--set", default="hgate2")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--out", default="results/elements/hgate_diag.jsonl")
p.add_argument("--safety", type=float, default=None, help="knob value for a knob-aware checkpoint (27 Dec 2026)")
a = p.parse_args()
if a.safety is not None:
    from dronerl.policies import teacher_policy
    pol = teacher_policy(a.ckpt, a.device, safety=a.safety)
else:
    pol = load_policy(a.ckpt, a.device)
st = elem_eval.load(a.set)
r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True,
                               params=getattr(pol, "params", None))
pos, vel, quat, gp = tr["pos"], tr["vel"], tr["quat"], tr["gates_passed"].long()      # (T,N,..)
live = tr["live"]
T, N = live.shape
hg = hgates(st)
geo = hgate_geometry(st)
rows = []
for i, k in torch.nonzero(hg).tolist():
    if int(tr["gates"][i]) < k:                     # never got to the gate before it... passed gates count: need >= k
        continue
    steps = torch.nonzero((gp[:, i] == k) & live[:, i])[:, 0]       # flying to gate k
    if len(steps) == 0:
        continue
    c = st.gate_pos[i, k]
    x, y, z = gate_axes(st.gate_yaw[i, k], st.gate_pitch[i, k], st.gate_roll[i, k])
    P, V = pos[steps, i], vel[steps, i]
    dplan = (P[:, :2] - c[:2]).norm(dim=-1)
    passed = int(tr["gates"][i]) > k
    def at(d):
        j = torch.nonzero(dplan < d)[:, 0]
        return int(j[0]) if len(j) else None
    sp = {d: (round(float(V[at(d)].norm()), 2) if at(d) is not None else None) for d in (6, 3, 1.5)}
    along = V @ x                                    # velocity along the pass direction
    climb = torch.atan2(along, V[:, :2].norm(dim=-1)).rad2deg()
    R = quat_to_mat(quat[steps, i])
    pitch_up = torch.asin((R[:, :, 0] @ x).clamp(-1, 1)).rad2deg()   # body x above the horizon toward the pass direction
    win = dplan < 3
    row = dict(course=i, gate=k, climbing=bool(st.gate_pitch[i, k] > 0), rise=round(float(geo["rise"][i, k]), 2), passed=passed,
               reason=None if passed else Reason(int(tr["reason"][i])).name, speed_6m=sp[6], speed_3m=sp[3], speed_1p5m=sp[1.5],
               vmax=round(float(geo["vmax"][i, k]), 2),
               climb_deg_1p5m=round(float(climb[at(1.5)]), 1) if at(1.5) is not None else None,
               climb_deg_max_3m=round(float(climb[win].max()), 1) if win.any() else None,
               pitch_up_max_3m=round(float(pitch_up[win].max()), 1) if win.any() else None)
    if not passed:
        e = P[-1] - c
        row.update(end_along=round(float(e @ x), 2), end_offset=round(float(torch.stack((e @ y, e @ z)).norm()), 2),
                   end_plan_dist=round(float(dplan[-1]), 2))
    rows.append(row)

passed = [w for w in rows if w["passed"]]
fail = [w for w in rows if not w["passed"]]
med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)
col = lambda ws, k: [w[k] for w in ws if w.get(k) is not None]
# course level (27 Dec 2026): courses with a diving horizontal gate vs climbs only, and the gate each failed course stopped at
okc = ok.cpu() if hasattr(ok, "cpu") else torch.as_tensor(ok)
dive_c = (hg & (st.gate_pitch < 0)).any(1)
climb_c = (hg & (st.gate_pitch > 0)).any(1) & ~dive_c
stop = tr["gates"].cpu().long()
kind_at = []
for i in torch.nonzero(~okc)[:, 0].tolist():
    k = int(stop[i])
    kind_at.append("dive" if (k < hg.shape[1] and bool(hg[i, k]) and bool(st.gate_pitch[i, k] < 0)) else
                   ("climb" if (k < hg.shape[1] and bool(hg[i, k])) else "other"))
course = dict(success=round(float(okc.float().mean()), 3), n_dive_courses=int(dive_c.sum()), success_dive_courses=round(float(okc[dive_c].float().mean()), 3) if dive_c.any() else None,
              n_climb_only=int(climb_c.sum()), success_climb_only=round(float(okc[climb_c].float().mean()), 3) if climb_c.any() else None,
              failed_at=dict(Counter(kind_at)), ok=[bool(x) for x in okc.tolist()])
summary = dict(checkpoint=a.ckpt, set=a.set, seed=a.seed, safety=a.safety, machine=platform.node(), course=course, reached=len(rows), passed=len(passed),
               diving_reached=sum(not w["climbing"] for w in rows), diving_passed=sum(not w["climbing"] for w in passed),
               climbing_reached=sum(w["climbing"] for w in rows), climbing_passed=sum(w["climbing"] for w in passed),
               fail_reasons=dict(Counter(w["reason"] for w in fail)),
               median={k: dict(passed=med(col(passed, k)), failed=med(col(fail, k))) for k in
                       ("speed_6m", "speed_3m", "speed_1p5m", "vmax", "climb_deg_1p5m", "climb_deg_max_3m", "pitch_up_max_3m", "rise")},
               fail_end_median=dict(along=med(col(fail, "end_along")), offset=med(col(fail, "end_offset")), plan_dist=med(col(fail, "end_plan_dist"))),
               share_fast=dict(failed=round(sum(1 for w in fail if w["speed_3m"] and w["speed_3m"] > w["vmax"]) / max(len(fail), 1), 3),
                               passed=round(sum(1 for w in passed if w["speed_3m"] and w["speed_3m"] > w["vmax"]) / max(len(passed), 1), 3)),
               fail_examples=[w["course"] for w in fail[:12]])
print(json.dumps({k: v for k, v in summary.items() if k != "course"} | {"course": {k: v for k, v in course.items() if k != "ok"}}, indent=1))
with open(a.out, "a") as fh:
    fh.write(json.dumps(dict(summary, rows=rows)) + "\n")
