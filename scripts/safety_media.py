"""Side-by-side clips of a safety-knob teacher on the same courses at two knob values (26 Dec 2026). Never overwrites a file.

    python scripts/safety_media.py --ckpt CKPT --tag NAME --out media/safety_knob_NAME_DATE [--set everything2] [--s 0 1] [--seed 11]

Flies every course of the set at each knob value with the same seed (the knob has its own random stream, so courses, start states and
disturbances are identical; only the policy's input differs), then picks: the two courses where both values succeed with the largest
lap-time difference, a course where the low value crashes and the high one finishes (if any), and the median both-succeed course.
Each clip shows the low value on the left, the high value on the right, in real time; the shorter flight holds its last frame.
Writes clips.jsonl and README.md (appended) in --out.
"""
import argparse, itertools, json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import Reason
from dronerl.evaluate import evaluate, flight
from dronerl.policies import teacher_policy
from dronerl.track import TrackCfg
from dronerl import video
import elem_eval

W, H, FPS = 960, 540, 50


def fly(ckpt, st, s, seed, device):
    pol = teacher_policy(ckpt, device, safety=s)
    assert pol.env_overrides.get("safety"), f"{ckpt} has no safety knob"
    if bool(elem_eval.tags(st)["any_motion"].any()):
        pol.env_overrides["route_replan"] = 20
    return evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=True), record=True)


def side_by_side(fa, fb, path, device):
    ga, gb = video._frames(fa, FPS, 1.0, W, H, device), video._frames(fb, FPS, 1.0, W, H, device)
    last = [None, None]

    def frames():
        for a, b in itertools.zip_longest(ga, gb):
            last[0] = a if a is not None else last[0]
            last[1] = b if b is not None else last[1]
            yield np.concatenate([last[0], last[1]], 1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    video._encode(frames(), path, FPS, (2 * W, H), crf=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="everything2")
    p.add_argument("--first", type=int, default=256, help="fly the first N courses of the set")
    p.add_argument("--s", type=float, nargs=2, default=[0.0, 1.0])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    st = elem_eval.load(a.set)
    st = type(st)(**{k: v[:a.first] for k, v in vars(st).items()})
    (ra, ta, ea, oka, lapa), (rb, tb, eb, okb, lapb) = (fly(a.ckpt, st, s, a.seed, a.device) for s in a.s)
    lo, hi = a.s
    n = len(st.n_gates)
    print(f"s={lo}: success {ra['success_rate']:.3f} s/gate {ra['s_per_gate']}; s={hi}: success {rb['success_rate']:.3f} s/gate {rb['s_per_gate']}", flush=True)
    both = torch.nonzero(oka & okb).flatten().tolist()
    picks = []
    if both:
        by_gain = sorted(both, key=lambda i: float(lapb[i] - lapa[i]), reverse=True)
        picks += [("faster", i) for i in by_gain[:2]]
        med = sorted(both, key=lambda i: float(lapa[i]))[len(both) // 2]
        if med not in [i for _, i in picks]:
            picks.append(("median", med))
    saved = torch.nonzero(~oka & okb).flatten().tolist()
    if saved:
        picks.append(("safe_finishes", saved[0]))
    spd = lambda tr, i: float(tr["vel"][:, i].norm(dim=-1)[tr["live"][:, i]].max())
    res = lambda ok, lap, tr, i: f"lap {float(lap[i]):.2f} s" if bool(ok[i]) else f"crash ({Reason(int(tr['reason'][i])).name})"
    os.makedirs(a.out, exist_ok=True)
    made = []
    for why, i in picks:
        g = int(st.n_gates[i])
        path = os.path.join(a.out, f"{a.tag}_{a.set}_course{i}_{g}gates_{why}_s{lo:g}_vs_s{hi:g}.mp4")
        if os.path.exists(path):
            print("exists, kept", path)
            continue
        fa = flight(ta, ea, i, f"safety {lo:g}: {res(oka, lapa, ta, i)}, top {spd(ta, i):.1f} m/s")
        fb = flight(tb, eb, i, f"safety {hi:g}: {res(okb, lapb, tb, i)}, top {spd(tb, i):.1f} m/s")
        fa["leds"] = fb["leds"] = True
        side_by_side(fa, fb, path, a.device)
        made.append(dict(file=path, course=i, gates=g, why=why, lo=dict(s=lo, result=res(oka, lapa, ta, i), top=spd(ta, i)),
                         hi=dict(s=hi, result=res(okb, lapb, tb, i), top=spd(tb, i))))
        print("wrote", path, flush=True)
    with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(dict(m, ckpt=a.ckpt, set=a.set, seed=a.seed)) + "\n")
    with open(os.path.join(a.out, "README.md"), "a") as fh:
        fh.write(f"\n## {a.tag} ({a.ckpt}): safety {lo:g} (left) vs {hi:g} (right), set {a.set} (first {n} courses), seed {a.seed}\n\n"
                 f"Same courses, start states and disturbances on both sides; only the knob differs. Real time.\n\n"
                 f"Whole selection: s={lo:g} success {ra['success_rate'] * 100:.1f} %, {ra['s_per_gate'] or float('nan'):.3f} s/gate; "
                 f"s={hi:g} success {rb['success_rate'] * 100:.1f} %, {rb['s_per_gate'] or float('nan'):.3f} s/gate.\n\n"
                 "| clip | why | left | right |\n|---|---|---|---|\n")
        for m in made:
            fh.write(f"| {os.path.basename(m['file'])} | {m['why']} | {m['lo']['result']}, top {m['lo']['top']:.1f} m/s | "
                     f"{m['hi']['result']}, top {m['hi']['top']:.1f} m/s |\n")
