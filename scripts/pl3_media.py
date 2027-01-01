"""Flight clips of three-gate power loops (test set of scripts/pl3_eval.py). Never overwrites a file.

    python scripts/pl3_media.py CKPT --tag p3a_it600 --out media/power_loops_3gate_preview --left 1 --right 1 --slowmo 4 [--fail 1]
        [--prefer touching|both|wide|any]

Flies every course of results/pl3/pl3.pt once (seed 11) and writes clips from --before s before the pass of gate x to --after s after
the pass of x+2: for each side the --left / --right successful flights (whole course flown) with the quickest element (x to x+2),
among those with the preferred spacing (touching: either spacing touching, 1.92 m; both: both touching; wide: both >= 3 m) when there are any. The
quickest of all clips is also written at 1/slowmo speed with SLOWMO in its name; --fail flights that crash inside the element.
Gates are drawn numbered (orange, the sign shows the gate's sequence number) with LED strips and the next gate flashing, unless
--plain (TrackCfg.numbers is appearance only: the flight is the same either way).
flights.jsonl in --out lists the clips.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pl3_eval import element, load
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
    p.add_argument("--prefer", default="touching", choices=["touching", "both", "wide", "any"])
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
    st = load("pl3")
    n = len(st.n_gates)
    r, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=not a.plain), record=True)
    print(f"{a.checkpoint}: success {r['success_rate']:.3f}", flush=True)
    has, k, h, lat = element(st)
    gp, live, got, reason = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu(), tr["reason"].cpu()
    step = lambda j: ((gp >= (k + j)[None]) & live).float().argmax(0)       # first step with gates k + j passed
    t0, t2 = step(1), step(3)                                               # x passed, x+2 passed
    done = got >= k + 3
    T = 1.92 + 1e-3
    pref = {"touching": (h < T) | (lat.abs() < T), "both": (h < T) & (lat.abs() < T), "wide": (h >= 3.0) & (lat.abs() >= 3.0), "any": torch.ones_like(done)}[a.prefer]
    dur = torch.where(ok & done, (t2 - t0).float() * DT, 1e9)
    made = []

    def desc(i):
        s = "left" if lat[i] > 0 else "right"
        sp = lambda v: "touching" if abs(float(v)) < T else f"{abs(float(v)):.1f}m"
        return s, f"up {sp(h[i])}, side {sp(lat[i])}"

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
                         gate_x=int(k[i]) + 1, up_m=round(float(h[i]), 3), side_m=round(float(lat[i]), 3), window_s=[round(s0 * DT, 2), round(s1 * DT, 2)]))
        print("wrote", path, flush=True)

    picks = []
    for side, cnt in (("left", a.left), ("right", a.right)):
        m = (lat > 0) if side == "left" else (lat < 0)
        cand = torch.where(m & pref, dur, 1e9)
        if not bool((cand < 1e8).any()):
            cand = torch.where(m, dur, 1e9)
        picks += [i for i in torch.argsort(cand).tolist()[:cnt] if float(cand[i]) < 1e8]
    for i in picks:
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(a.before / DT), int(t2[i]) + int(a.after / DT) + 1,
             f"{a.tag}: power loop {side}, gates {g}-{g + 2} ({sp}), element {float(dur[i]):.2f} s", f"{a.tag}_{side}_ok_course{i}_gates{g}-{g + 2}_{float(dur[i]):.2f}s.mp4")
    if picks and a.slowmo > 1:
        i = min(picks, key=lambda j: float(dur[j]))
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(0.3 / DT), int(t2[i]) + int(0.3 / DT) + 1,
             f"{a.tag}: power loop {side}, gates {g}-{g + 2} ({sp}), {1 / a.slowmo:g}x speed", f"{a.tag}_{side}_ok_course{i}_gates{g}-{g + 2}_SLOWMO_{1 / a.slowmo:g}x.mp4", slowmo=a.slowmo)
    bad = [i for i in range(n) if not ok[i] and int(got[i]) in (int(k[i]) + 1, int(k[i]) + 2) and int(reason[i]) == int(Reason.HIT_GATE)]
    for i in bad[:a.fail]:
        side, sp = desc(i)
        g = int(k[i]) + 1
        clip(i, int(t0[i]) - int(a.before / DT), int(live[:, i].sum()) + int(0.8 / DT),
             f"{a.tag}: power loop {side}, gates {g}-{g + 2} ({sp}): HIT_GATE after gate {int(got[i])}", f"{a.tag}_{side}_fail_course{i}_gates{g}-{g + 2}_HIT_GATE.mp4")
    with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(m) + "\n")
