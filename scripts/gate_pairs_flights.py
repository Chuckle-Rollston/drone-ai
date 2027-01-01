"""Replay videos of flights through gate pairs and decoys, on the fixed test set (scripts/gate_pairs_eval.py).

    python scripts/gate_pairs_flights.py runs/l1ad/best.pt --hardest-ok 2 --decoy-ok 1 --out media/gate_pairs_flights --tag l1ad
    python scripts/gate_pairs_flights.py runs/l1ad/start.pt --hardest-crash 1 --out media/gate_pairs_flights --tag l1z

Kinds of flight:
  hardest-ok     the next gate stands beside the one just flown (a crossover pair with j = i + 1) and the drone loops back
                 through it and finishes the course
  hardest-crash  the drone crashes while that looping gate is next
  decoy-ok       the drone passes the real gate beside a decoy (wrong number) and finishes
Each video is cut to the 4 s before and 1.5 s after the event (pass or crash). Decoys and partners are drawn like every gate
(numbers, LEDs; only the next real gate flashes). Never overwrites a file.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, TrackState
from dronerl.video import write_replay

DT = 0.01
p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--testset", default="results/gate_pairs/testset.pt")
p.add_argument("--courses", type=int, default=512)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--hardest-ok", type=int, default=0)
p.add_argument("--hardest-crash", type=int, default=0)
p.add_argument("--decoy-ok", type=int, default=0)
p.add_argument("--out", default="media/gate_pairs_flights")
p.add_argument("--tag", required=True)
p.add_argument("--device", default="cpu", help="for the flights")
p.add_argument("--render", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--before", type=float, default=4.0)
p.add_argument("--after", type=float, default=1.5)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

ts = torch.load(a.testset, weights_only=False)
st = TrackState(**{k: v[:a.courses] for k, v in ts["state"].items()})
gen = {k: v for k, v in ts["gen"].items() if k not in ("pair_p", "decoy_p", "ref_path")}
ccfg = TrackCfg(**{**gen, "pair_p": 0.0, "decoy_p": 0.0}, layout=st, layout_ref=ts["ref"][:a.courses], numbers=True)
pol = load_policy(a.checkpoint, a.device)
r, tr, env, ok, lap = evaluate(pol, a.courses, 1.0, a.device, a.seed, course_cfg=ccfg, record=True)
print(f"{a.checkpoint}: success {r['success_rate']:.3f}", flush=True)
S = env.course.state
mate, n_g, dn = S.mate.cpu(), S.n_gates.cpu(), S.decoy_num.cpu()
passed, reason = tr["gates"].cpu(), tr["reason"].cpu()
gp = tr["gates_passed"].cpu()                                                      # (T,N)
live = tr["live"].cpu()


def event_step(i, count):
    """First step at which episode i has passed `count` gates, or its last step."""
    hit = torch.where(gp[:, i] >= count)[0]
    return int(hit[0]) if len(hit) else int(live[:, i].sum()) - 1


found = {"hardest-ok": [], "hardest-crash": [], "decoy-ok": []}
for i in range(a.courses):
    n = int(n_g[i])
    for c in range(n):
        m = int(mate[i, c])
        if m == c + 1 and c >= 1:                                   # gate c+1 (0-based) loops back beside gate c
            if ok[i] and passed[i] > m:
                found["hardest-ok"].append((i, c, m, event_step(i, m + 1)))
            elif int(reason[i]) == 1 and int(passed[i]) == m:     # HIT_GATE while it was next
                found["hardest-crash"].append((i, c, m, int(live[:, i].sum()) - 1))
        if m >= n and ok[i]:                                        # decoy beside real gate c
            found["decoy-ok"].append((i, c, m, event_step(i, c + 1)))
found["decoy-ok"].sort(key=lambda e: (e[1] < 2, int(dn[e[0], e[2]]) != e[1] + 2))   # from gate 3 on (approach in view), plausible number first
print({k: len(v) for k, v in found.items()}, flush=True)

made = []
for kind, want in (("hardest-ok", a.hardest_ok), ("hardest-crash", a.hardest_crash), ("decoy-ok", a.decoy_ok)):
    seen = set()
    for i, c, m, ev in found[kind]:
        if want <= 0:
            break
        if i in seen:
            continue
        seen.add(i)
        want -= 1
        if kind == "decoy-ok":
            what = f"gate {c + 1} beside a decoy showing {int(dn[i, m])}"
        else:
            what = f"gate {m + 1} beside gate {c + 1}, just flown"
        res = {"hardest-ok": "loops back through it", "hardest-crash": "crashes", "decoy-ok": "picks the real gate"}[kind]
        f = flight(tr, env, i, f"{a.tag}: {what}; {res}")
        t0, t1 = max(0, ev - int(a.before / DT)), min(len(f["pos"]), ev + int(a.after / DT) + 1)
        for k in ("pos", "quat", "vel", "action", "gates_passed"):
            f[k] = f[k][t0:t1]
        f["leds"] = True
        path = os.path.join(a.out, f"{a.tag}_{kind}_course{i}.mp4")
        if os.path.exists(path):
            print("exists, skipped:", path)
            continue
        write_replay(f, path, device=a.render)
        made.append(dict(file=path, checkpoint=a.checkpoint, seed=a.seed, course=i, kind=kind, gate=c + 1, companion=m + 1,
                         decoy_number=int(dn[i, m]) if m >= int(n_g[i]) else None, success=bool(ok[i]), reason=int(reason[i]),
                         window_s=[round(t0 * DT, 2), round(t1 * DT, 2)]))
        print("wrote", path, flush=True)
with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
    for m in made:
        fh.write(json.dumps(m) + "\n")
