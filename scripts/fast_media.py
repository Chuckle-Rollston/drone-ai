"""Clips of the fast teacher on long courses with a power loop AND a split-S (results/fast/fast.pt), with the base beside it.
Never overwrites a file.

    python scripts/fast_media.py --final CKPT --base CKPT --out media/fast_long --tag fs2a [--n 3] [--seed 11]

Flies every course of the fast set once with both checkpoints (same seed, so the same disturbances), keeps courses where both
succeed and picks: the largest lap-time gain, the median gain, and (if different) the largest gain among courses with the split-S
before the loop. Per course: the final drone over the whole course in real time; the element section (1 s before the first element
to 1 s after the second) at 0.25x; and a side-by-side (base left, final right, both real time, the HUD shows time and speed).
Writes clips.jsonl in --out.
"""
import argparse, itertools, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_eval import elements, load
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg
from dronerl import video

DT = 0.01

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--base-tag", default="dv1c400")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = load("fast")
    n = len(st.n_gates)
    cc = TrackCfg(layout=st, numbers=True)
    runs = {}
    for name, ck in (("final", a.final), ("base", a.base)):
        r, tr, env, ok, lap = evaluate(load_policy(ck, a.device), n, 1.0, a.device, a.seed, course_cfg=cc, record=True)
        runs[name] = (tr, env, ok, lap)
        print(f"{name} {ck}: success {r['success_rate']:.3f}, s/gate {r['s_per_gate']:.3f}", flush=True)
    okb = runs["final"][2] & runs["base"][2]
    gain = torch.where(okb, runs["base"][3] - runs["final"][3], -1e9)
    x, U = elements(st)
    order = torch.argsort(gain, descending=True).tolist()
    good = [i for i in order if float(gain[i]) > -1e8]
    picks = [good[0], good[len(good) // 2]] if good else []
    before = [i for i in good if int(U[i]) < int(x[i])]
    if before and before[0] not in picks:
        picks.append(before[0])
    picks = picks[:a.n]
    gp = runs["final"][0]["gates_passed"].cpu()
    live = runs["final"][0]["live"].cpu()
    made = []

    def traj(name, i, title):
        tr, env, ok, lap = runs[name]
        f = flight(tr, env, i, title)
        f["leds"] = True
        return f

    for i in picks:
        lf, lb = float(runs["final"][3][i]), float(runs["base"][3][i])
        g = int(st.n_gates[i])
        stem = f"course{i}_{g}gates"
        # 1. whole course, real time
        path = os.path.join(a.out, f"{a.tag}_{stem}_lap{lf:.2f}s.mp4")
        if not os.path.exists(path):
            video.write_replay(traj("final", i, f"{a.tag}: {g} gates, power loop + split-S, lap {lf:.2f} s"), path, device=a.device)
            made.append(dict(file=path, course=i, kind="full", lap=lf))
            print("wrote", path, flush=True)
        # 2. element section, 0.25x
        lo, hi = min(int(x[i]), int(U[i])), max(int(x[i]) + 2, int(U[i]) + 1)
        step = lambda j: int(((gp[:, i] >= j) & live[:, i]).float().argmax())
        s0, s1 = max(0, step(lo) - 100), step(hi + 1) + 100
        path = os.path.join(a.out, f"{a.tag}_{stem}_elements_SLOWMO_0.25x.mp4")
        if not os.path.exists(path):
            f = traj("final", i, f"{a.tag}: power loop + split-S (gates {lo + 1}-{hi + 1}), 0.25x speed")
            for k in ("pos", "quat", "vel", "action", "gates_passed"):
                f[k] = f[k][s0:s1]
            video.write_replay(f, path, slowmo=4.0, device=a.device)
            made.append(dict(file=path, course=i, kind="slowmo", window_s=[s0 * DT, s1 * DT]))
            print("wrote", path, flush=True)
        # 3. side by side, real time
        path = os.path.join(a.out, f"{a.tag}_vs_{a.base_tag}_{stem}_{lb:.2f}s_vs_{lf:.2f}s.mp4")
        if not os.path.exists(path):
            W, H = 960, 540
            fb = video._frames(traj("base", i, f"BASE {a.base_tag}: lap {lb:.2f} s"), 50, 1.0, W, H, a.device)
            ff = video._frames(traj("final", i, f"FAST {a.tag}: lap {lf:.2f} s"), 50, 1.0, W, H, a.device)
            last = [None, None]

            def both():
                for b, f in itertools.zip_longest(fb, ff):
                    last[0] = b if b is not None else last[0]
                    last[1] = f if f is not None else last[1]
                    yield np.concatenate([last[0], last[1]], 1)
            video._encode(both(), path, 50, (2 * W, H), crf=19)
            made.append(dict(file=path, course=i, kind="side_by_side", lap_base=lb, lap_final=lf))
            print("wrote", path, flush=True)
    with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(dict(m, final=a.final, base=a.base, seed=a.seed)) + "\n")
