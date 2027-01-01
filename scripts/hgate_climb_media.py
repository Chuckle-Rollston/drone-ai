"""Climbing horizontal-gate clips of a knob teacher against a base (28 Dec 2026). Never overwrites a file; off-screen only.

    python scripts/hgate_climb_media.py --ckpt runs/teachers/sf3h_00400.pt --tag sf3h_400 --base runs/teachers/sf3b_00400.pt \
        --base-tag sf3b_400 --out media/hgate_climb_sf3h_400_20261228

Flies the hgate set (climb-only courses: horizontal gates that all climb, as in scripts/hgate_diag.py) with one seed: the teacher at
s=1, the base at s=1 and the teacher at s=0 (same courses, start states and disturbances). Writes
- up to --successes teacher successes at s=1 on climb-only courses (most climbing gates first), real time and 0.5x;
- one side-by-side, base (left) vs teacher (right) at s=1, on a climb-only course the base fails and the teacher passes;
- one side-by-side, teacher at s=0 (left) vs s=1 (right), on a climb-only course both pass (largest lap difference),
plus clips.jsonl and README.md.
"""
import argparse, json, os, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import Reason
from dronerl.evaluate import evaluate, flight
from dronerl.policies import teacher_policy
from dronerl.track import TrackCfg, hgates
from dronerl import video
import elem_eval
from safety_media import side_by_side

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--base", required=True)
p.add_argument("--base-tag", required=True)
p.add_argument("--out", required=True)
p.add_argument("--set", default="hgate")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--successes", type=int, default=3)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)


def safe(name):
    path = os.path.join(a.out, name)
    assert not os.path.exists(path), f"{path} exists"
    return path


def fly(ckpt, s, st):
    pol = teacher_policy(ckpt, a.device, safety=s)
    assert pol.env_overrides.get("safety"), f"{ckpt} has no safety knob"
    return evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=True), record=True)


st = elem_eval.load(a.set)
hg = hgates(st)
climbs = (hg & (st.gate_pitch > 0)).sum(1)
climb_only = (climbs > 0) & ~(hg & (st.gate_pitch < 0)).any(1)
runs = {"t1": fly(a.ckpt, 1.0, st), "b1": fly(a.base, 1.0, st), "t0": fly(a.ckpt, 0.0, st)}
ok = {k: v[3] for k, v in runs.items()}
lap = {k: v[4] for k, v in runs.items()}
rate = {k: float(ok[k][climb_only].float().mean()) for k in runs}
print({k: round(v * 100, 1) for k, v in rate.items()}, "climb-only courses", int(climb_only.sum()), flush=True)
spd = lambda k, i: float(runs[k][1]["vel"][:, i].norm(dim=-1)[runs[k][1]["live"][:, i]].max())


def res(k, i):
    tr = runs[k][1]
    if bool(ok[k][i]):
        return f"lap {float(lap[k][i]):.2f} s"
    return f"crash ({Reason(int(tr['reason'][i])).name}) at gate {int(tr['gates'][i])}/{int(st.n_gates[i])}"


def fl(k, i, title):
    f = flight(runs[k][1], runs[k][2], i, title)
    f["leds"] = True
    return f


notes = []
score = climbs.float() * 100 + st.n_gates.float()
# 1. teacher successes on climb-only courses, s = 1
cand = [int(i) for i in torch.where(climb_only & ok["t1"], score, -1.0).argsort(descending=True) if bool(climb_only[i] & ok["t1"][i])]
for i in cand[:a.successes]:
    name = f"climb_{a.tag}_s1_success_course{i}_{int(climbs[i])}climbs.mp4"
    f = flight(runs["t1"][1], runs["t1"][2], i, f"Climbing horizontal gates: {a.tag}, safety 1")
    video.write_replay(f, safe(name), device=a.device)
    video.write_replay(f, safe(name.replace(".mp4", "_0.5x.mp4")), slowmo=2.0, device=a.device)
    notes.append(dict(file=name, kind="success", course=i, climbs=int(climbs[i]), gates=int(st.n_gates[i]), result=res("t1", i), top=spd("t1", i)))
    print(notes[-1], flush=True)
# 2. base fails, teacher passes (s = 1)
cand = [int(i) for i in torch.where(climb_only & ok["t1"] & ~ok["b1"], score, -1.0).argsort(descending=True)
        if bool(climb_only[i] & ok["t1"][i] & ~ok["b1"][i])]
if cand:
    i = cand[0]
    name = f"climb_{a.base_tag}_vs_{a.tag}_s1_course{i}.mp4"
    side_by_side(fl("b1", i, f"{a.base_tag}, safety 1: {res('b1', i)}"), fl("t1", i, f"{a.tag}, safety 1: {res('t1', i)}"), safe(name), a.device)
    notes.append(dict(file=name, kind="base_fails_teacher_passes", course=i, climbs=int(climbs[i]), gates=int(st.n_gates[i]),
                      left=dict(ckpt=a.base, s=1.0, result=res("b1", i), top=spd("b1", i)),
                      right=dict(ckpt=a.ckpt, s=1.0, result=res("t1", i), top=spd("t1", i)), n_such=len(cand)))
    print(notes[-1], flush=True)
# 3. teacher s = 0 vs s = 1, both pass, largest lap difference
both = [int(i) for i in torch.nonzero(climb_only & ok["t0"] & ok["t1"]).flatten()]
if both:
    i = max(both, key=lambda j: float(lap["t1"][j] - lap["t0"][j]))
    name = f"climb_{a.tag}_course{i}_s0_vs_s1.mp4"
    side_by_side(fl("t0", i, f"{a.tag}, safety 0: {res('t0', i)}, top {spd('t0', i):.1f} m/s"),
                 fl("t1", i, f"{a.tag}, safety 1: {res('t1', i)}, top {spd('t1', i):.1f} m/s"), safe(name), a.device)
    notes.append(dict(file=name, kind="s0_vs_s1", course=i, climbs=int(climbs[i]), gates=int(st.n_gates[i]),
                      left=dict(s=0.0, result=res("t0", i), top=spd("t0", i)), right=dict(s=1.0, result=res("t1", i), top=spd("t1", i))))
    print(notes[-1], flush=True)

with open(safe("clips.jsonl"), "w") as fh:
    for n in notes:
        fh.write(json.dumps(dict(n, seed=a.seed, set=a.set)) + "\n")
with open(safe("README.md"), "w") as fh:
    fh.write(f"# Climbing horizontal gates: {a.tag} (`{a.ckpt}`) vs {a.base_tag} (`{a.base}`)\n\n"
             f"Off-screen renders on the M1 Pro, set `results/elements/{a.set}.pt` (all {len(st.n_gates)} courses), seed {a.seed}. "
             f"Climb-only courses ({int(climb_only.sum())}): every horizontal gate on the course climbs (no dives; dives are parked). "
             "Same courses, start states and disturbances in every flight; side-by-sides play in real time, the shorter flight holds "
             "its last frame.\n\n"
             f"Success on the climb-only courses in this render run (one seed): {a.tag} s=1 {rate['t1'] * 100:.1f} %, "
             f"{a.base_tag} s=1 {rate['b1'] * 100:.1f} %, {a.tag} s=0 {rate['t0'] * 100:.1f} %. Two-seed diagnosis (M1 Pro, seeds 11 / 12): "
             "sf3h 400 65.1 % at s=1 and 53.0 % at s=0; sf3b 400 57.4 % at s=1 and 52.5 % at s=0; climbing gates passed at s=1 "
             "88.4 % vs 82.3 %.\n\n")
    for n in notes:
        if n["kind"] == "success":
            fh.write(f"- `{n['file']}` (and `_0.5x`): {a.tag} at s=1, course {n['course']}, {n['gates']} gates of which {n['climbs']} "
                     f"climbing horizontal; {n['result']}, top {n['top']:.1f} m/s\n")
        elif n["kind"] == "base_fails_teacher_passes":
            fh.write(f"- `{n['file']}`: left {a.base_tag} at s=1, {n['left']['result']}; right {a.tag} at s=1, {n['right']['result']}. "
                     f"Course {n['course']} ({n['gates']} gates, {n['climbs']} climbing); {n['n_such']} climb-only courses where the base "
                     "fails and the teacher passes in this run\n")
        else:
            fh.write(f"- `{n['file']}`: {a.tag} at s=0 (left, {n['left']['result']}, top {n['left']['top']:.1f} m/s) vs s=1 (right, "
                     f"{n['right']['result']}, top {n['right']['top']:.1f} m/s), course {n['course']} ({n['gates']} gates, "
                     f"{n['climbs']} climbing); largest lap difference among courses both pass\n")
print("done", a.out, flush=True)
