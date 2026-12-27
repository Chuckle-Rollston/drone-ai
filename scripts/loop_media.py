"""Flight clips of power loops (loop test set of scripts/loop_eval.py). Never overwrites a file.

    python scripts/loop_media.py CKPT --tag t2m --ok 3 --crash 1 --slowmo 4 --out media/power_loops

Flies every course of results/loops/loops.pt once (seed 11). Writes clips from --before s before the first pass of the looped gate
to --after s after the second pass: the --ok successful flights with the quickest loops (first to second pass), and --crash flights
that hit the gate on the way back through (HIT_GATE on the loop leg). The quickest loop is also written at 1/slowmo speed with
SLOWMO in its name. A flights.jsonl in --out lists every clip.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_eval import load
from dronerl.course import Reason
from dronerl.track import TrackCfg, loop_legs

DT = 0.01

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--out", default="media/power_loops")
    p.add_argument("--tag", default="t2m")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--ok", type=int, default=3)
    p.add_argument("--crash", type=int, default=1)
    p.add_argument("--slowmo", type=float, default=4.0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--before", type=float, default=1.5)
    p.add_argument("--after", type=float, default=1.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from dronerl.evaluate import evaluate, flight
    from dronerl.policies import load_policy
    from dronerl.video import write_replay
    st = load("loops")
    n = len(st.n_gates)
    r, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True)
    print(f"{a.checkpoint}: success {r['success_rate']:.3f}", flush=True)
    j = loop_legs(st).float().argmax(1).long()            # gate column j = second visit; first visit j - 1
    gp, live, got, reason = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu(), tr["reason"].cpu()
    first = ((gp >= j[None]) & live).float().argmax(0)    # step of the first pass (gates_passed reaches j)
    second = ((gp >= j[None] + 1) & live).float().argmax(0)
    looped = got >= j + 1
    made = []

    def clip(i, t0, t1, title, name, slowmo=1.0):
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            print("exists, skipped:", path)
            return
        f = flight(tr, env, i, title)
        t0, t1 = max(0, t0), min(len(f["pos"]), t1)
        for k in ("pos", "quat", "vel", "action", "gates_passed"):
            f[k] = f[k][t0:t1]
        write_replay(f, path, slowmo=slowmo, device=a.device)
        made.append(dict(file=path, checkpoint=a.checkpoint, seed=a.seed, course=i, title=title, success=bool(ok[i]), slowmo=slowmo,
                         window_s=[round(t0 * DT, 2), round(t1 * DT, 2)]))
        print("wrote", path, flush=True)

    dur = torch.where(looped & ok, (second - first).float() * DT, 1e9)
    order = torch.argsort(dur).tolist()
    for rank, i in enumerate(order[:a.ok]):
        d, g = float(dur[i]), int(j[i])
        v = float(tr["vel"][first[i], i].norm())
        title = f"{a.tag}: power loop through gate {g} (visits {g}/{g + 1}), loop {d:.2f} s, entry {v:.1f} m/s"
        clip(i, int(first[i]) - int(a.before / DT), int(second[i]) + int(a.after / DT) + 1, title,
             f"{a.tag}_loop_ok_course{i}_gate{g}_{d:.2f}s.mp4")
        if rank == 0 and a.slowmo > 1:
            clip(i, int(first[i]) - int(0.3 / DT), int(second[i]) + int(0.3 / DT) + 1, title + f", {1 / a.slowmo:g}x speed",
                 f"{a.tag}_loop_ok_course{i}_gate{g}_SLOWMO_{1 / a.slowmo:g}x.mp4", slowmo=a.slowmo)
    hit = [i for i in range(n) if not ok[i] and int(got[i]) == int(j[i]) and int(reason[i]) == int(Reason.HIT_GATE)]
    for i in hit[:a.crash]:
        g, end = int(j[i]), int(live[:, i].sum()) - 1
        clip(i, int(first[i]) - int(a.before / DT), end + int(0.8 / DT), f"{a.tag}: power loop through gate {g}: HIT_GATE on the way back",
             f"{a.tag}_loop_fail_course{i}_gate{g}_HIT_GATE.mp4")
    with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(m) + "\n")
