"""Flight clips of split-S elements (test set of scripts/split_eval.py). Never overwrites a file.

    python scripts/split_media.py CKPT --tag sp1a --out media/split_s --left 1 --right 1 --slowmo 4 [--fail 1] [--prefer touching|wide|any]

Flies every course of results/split/split.pt once (seed 11) and writes clips from --before s before the pass of U to --after s after
the pass of L: for each exit side (the leg after L turning left or right) the --left / --right successful flights (whole course
flown) with the quickest element (U to L), among those with the preferred spacing (touching: 1.92 m; wide: >= 3 m) when there are
any. The quickest of all clips is also written at 1/slowmo speed with SLOWMO in its name; --fail flights that crash between U and L.
Gates are drawn numbered with LED strips and the next gate flashing, unless --plain. flights.jsonl in --out lists the clips.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_eval import element, load
from dronerl.course import Reason
from dronerl.track import TrackCfg

DT = 0.01

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--left", type=int, default=1)
    p.add_argument("--right", type=int, default=1)
    p.add_argument("--fail", type=int, default=0)
    p.add_argument("--prefer", default="touching", choices=["touching", "wide", "any"])
    p.add_argument("--slowmo", type=float, default=4.0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--before", type=float, default=1.2)
    p.add_argument("--after", type=float, default=0.8)
    p.add_argument("--plain", action="store_true", help="plain gates without number signs and LEDs (the default draws them as the "
                   "student camera sees generator-2 courses: orange numbered gates, LED strips, the next gate flashing)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from dronerl.evaluate import evaluate, flight
    from dronerl.policies import load_policy
    from dronerl.video import write_replay
    st = load()
    n = len(st.n_gates)
    r, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=not a.plain), record=True)
    print(f"{a.checkpoint}: success {r['success_rate']:.3f}", flush=True)
    has, k, h, ex = element(st)
    gp, live, got, reason = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu(), tr["reason"].cpu()
    step = lambda j: ((gp >= (k + j)[None]) & live).float().argmax(0)       # first step with gates k + j passed
    t0, t2 = step(1), step(2)                                               # U passed, L passed
    done = got >= k + 2
    T = 1.92 + 1e-3
    pref = {"touching": h < T, "wide": h >= 3.0, "any": torch.ones_like(done)}[a.prefer]
    dur = torch.where(ok & done, (t2 - t0).float() * DT, 1e9)
    made = []

    def desc(i):
        s = "left" if ex[i] > 0 else "right"
        return s, ("touching" if float(h[i]) < T else f"{float(h[i]):.1f}m") + f", exit {s}"

    def clip(i, s0, s1, title, name, slowmo=1.0):
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            print("exists, skipped:", path)
            return
        f = flight(tr, env, i, title)
        f["leds"] = not a.plain                         # LED strips, the next gate flashing (video.py)
        s0, s1 = max(0, s0), min(len(f["pos"]), s1)
        for key in ("pos", "quat", "vel", "action", "gates_passed"):
            f[key] = f[key][s0:s1]
        write_replay(f, path, slowmo=slowmo, device=a.device)
        made.append(dict(file=path, checkpoint=a.checkpoint, seed=a.seed, course=i, title=title, success=bool(ok[i]), slowmo=slowmo,
                         gate_u=int(k[i]) + 1, spacing_m=round(float(h[i]), 3), exit=side, window_s=[round(s0 * DT, 2), round(s1 * DT, 2)]))
        print("wrote", path, flush=True)

    picks = []
    for side, cnt in (("left", a.left), ("right", a.right)):
        m = (ex > 0) if side == "left" else (ex < 0)
        cand = torch.where(m & pref, dur, 1e9)
        if not bool((cand < 1e8).any()):
            cand = torch.where(m, dur, 1e9)
        picks += [i for i in torch.argsort(cand).tolist()[:cnt] if float(cand[i]) < 1e8]
    for i in picks:
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(a.before / DT), int(t2[i]) + int(a.after / DT) + 1,
             f"{a.tag}: split-S, gates {g}-{g + 1} ({sp}), U to L {float(dur[i]):.2f} s", f"{a.tag}_exit{side}_ok_course{i}_gates{g}-{g + 1}_{float(dur[i]):.2f}s.mp4")
    if picks and a.slowmo > 1:
        i = min(picks, key=lambda j: float(dur[j]))
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(0.3 / DT), int(t2[i]) + int(0.3 / DT) + 1,
             f"{a.tag}: split-S, gates {g}-{g + 1} ({sp}), {1 / a.slowmo:g}x speed", f"{a.tag}_exit{side}_ok_course{i}_gates{g}-{g + 1}_SLOWMO_{1 / a.slowmo:g}x.mp4", slowmo=a.slowmo)
    bad = [i for i in range(n) if not ok[i] and int(got[i]) == int(k[i]) + 1 and int(reason[i]) in (int(Reason.HIT_GATE), int(Reason.HIT_GROUND))]
    for i in bad[:a.fail]:
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(a.before / DT), int(live[:, i].sum()) + int(0.8 / DT),
             f"{a.tag}: split-S, gates {g}-{g + 1} ({sp}): {Reason(int(reason[i])).name} after gate {int(got[i])}", f"{a.tag}_exit{side}_fail_course{i}_gates{g}-{g + 1}_{Reason(int(reason[i])).name}.mp4")
    with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(m) + "\n")
