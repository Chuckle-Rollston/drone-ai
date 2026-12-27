"""Failure clips on horizontal gates (25 Dec 2026): flights of CKPT on the hgate2 set picked from hgate_diag.py's rows (the last
entry for CKPT in results/elements/hgate_diag.jsonl): N frame hits at the horizontal gate, one miss, one pass for contrast.

    python scripts/hgate_clips.py CKPT --out media/hgate_failures_el2a_1000_20261225 [--n 3]

Writes real-time and 0.5x clips, clips.jsonl and README.md; refuses to overwrite. Off-screen rendering."""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg
from dronerl.video import write_replay
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=3)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
diag = [json.loads(l) for l in open("results/elements/hgate_diag.jsonl") if json.loads(l)["checkpoint"] == a.ckpt][-1]
rows = diag["rows"]
hits = [w for w in rows if w["reason"] == "HIT_GATE"]
hits.sort(key=lambda w: w["speed_1p5m"] or 0)
pick = [("frame_hit", hits[int(q * (len(hits) - 1))]) for q in ([0.5] if a.n == 1 else [i / (a.n - 1) for i in range(a.n)])]
pick += [("miss", w) for w in rows if w["reason"] == "MISSED_GATE"][:1] + [("pass", w) for w in rows if w["passed"]][:1]
st = elem_eval.load("hgate2")
pol = load_policy(a.ckpt, a.device)
ov = getattr(pol, "env_overrides", None)
if ov:
    ov["route_replan"] = 20
r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True,
                               params=getattr(pol, "params", None))
tag = a.ckpt.replace("runs/", "").replace("/ckpt_0", "_").replace(".pt", "")
notes = []
for what, w in pick:
    i = w["course"]
    desc = f"{what}: course {i}, horizontal gate {w['gate'] + 1} ({'climbing' if w['climbing'] else 'diving'}, rise {w['rise']} m), " \
           f"{w['speed_1p5m']} m/s at 1.5 m (feasible {w['vmax']}), climb {w['climb_deg_1p5m']} deg"
    name = f"hgate_{tag}_{what}_course{i}.mp4"
    f = flight(tr, env, i, f"Horizontal gate, {tag}: {what.replace('_', ' ')} ({w['speed_1p5m']} m/s, {w['climb_deg_1p5m']} deg climb)")
    for slow, nm in ((1.0, name), (2.0, name.replace(".mp4", "_0.5x.mp4"))):
        path = os.path.join(a.out, nm)
        assert not os.path.exists(path), path
        write_replay(f, path, slowmo=slow, device=a.device)
    notes.append(dict(file=name, **w))
    print(desc, flush=True)
with open(os.path.join(a.out, "clips.jsonl"), "x") as fh:
    for n in notes:
        fh.write(json.dumps(n) + "\n")
with open(os.path.join(a.out, "README.md"), "x") as fh:
    fh.write(f"# Horizontal-gate failures of `{a.ckpt}` (hgate2 set, seed {a.seed}, Studio, off-screen)\n\n"
             f"Whole set: {diag['passed']} of {diag['reached']} reached horizontal gates passed; median speed at 1.5 m (plan) from the "
             f"gate {diag['median']['speed_1p5m']['failed']} m/s on failures vs a feasible {diag['median']['vmax']['failed']} m/s; "
             f"median climb angle {diag['median']['climb_deg_1p5m']['failed']} deg (90 = vertical). The policy does not brake and "
             f"does not pull up: it tries to thread the opening on a shallow ramp.\n\nEach clip real time and 0.5x:\n\n")
    for n in notes:
        fh.write(f"- `{n['file']}`: {'passed' if n['passed'] else n['reason']}, course {n['course']}, gate {n['gate'] + 1}, "
                 f"{n['speed_1p5m']} m/s at 1.5 m, feasible {n['vmax']} m/s, climb {n['climb_deg_1p5m']} deg\n")
