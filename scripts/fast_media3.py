"""Side-by-side clips of up to three checkpoints on fast-set courses (results/fast/fast.pt). Never overwrites a file.

    python scripts/fast_media3.py --ckpts A B C --tags fs2a fs3a fs3b --out media/fast_long_v2 [--n 3] [--seed 11]

Flies every course once with each checkpoint (same seed, same disturbances). Picks, among courses where all succeed: the largest
lap gain of the last checkpoint over the first, the median gain, and (if different) the largest gain with the split-S before the
loop; if fewer than --n courses qualify, courses where the first succeeds fill in (a crashing panel then shows the crash). Per
course: all panels side by side in real time (the HUD shows time and speed; a finished panel holds its last frame), and the element
section (1 s before the first element to 1 s after the second, the window of the first checkpoint's flight per panel) at 0.25x.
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
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--W", type=int, default=800)
    p.add_argument("--H", type=int, default=450)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    assert len(a.ckpts) == len(a.tags)
    os.makedirs(a.out, exist_ok=True)
    st = load("fast")
    n = len(st.n_gates)
    cc = TrackCfg(layout=st, numbers=True)
    runs = []
    for ck, t in zip(a.ckpts, a.tags):
        r, tr, env, ok, lap = evaluate(load_policy(ck, a.device), n, 1.0, a.device, a.seed, course_cfg=cc, record=True)
        runs.append((tr, env, ok.cpu(), lap.cpu()))
        print(f"{t} {ck}: success {r['success_rate']:.3f}, s/gate {r['s_per_gate']:.3f}", flush=True)
    allok = torch.stack([r[2] for r in runs]).all(0)
    gain = torch.where(allok, runs[0][3] - runs[-1][3], -1e9)
    x, U = elements(st)
    good = [i for i in torch.argsort(gain, descending=True).tolist() if float(gain[i]) > -1e8]
    picks = [good[0], good[len(good) // 2]] if len(good) >= 2 else list(good)
    before = [i for i in good if int(U[i]) < int(x[i])]
    if before and before[0] not in picks:
        picks.append(before[0])
    if len(picks) < a.n:
        extra = [i for i in torch.argsort(runs[0][3]).tolist() if bool(runs[0][2][i]) and i not in picks]
        picks += extra[:a.n - len(picks)]
    picks = picks[:a.n]
    made = []

    def traj(k, i, title):
        tr, env, ok, lap = runs[k]
        f = flight(tr, env, i, title)
        f["leds"] = True
        return f

    def label(k, i):
        ok, lap = bool(runs[k][2][i]), float(runs[k][3][i])
        return f"{a.tags[k]}: lap {lap:.2f} s" if ok else f"{a.tags[k]}: crashed / failed"

    def side(frames, path):
        last = [None] * len(frames)

        def gen():
            for fr in itertools.zip_longest(*frames):
                for j, f in enumerate(fr):
                    last[j] = f if f is not None else last[j]
                yield np.concatenate(last, 1)
        video._encode(gen(), path, 50, (len(frames) * a.W, a.H), crf=20)

    for i in picks:
        g = int(st.n_gates[i])
        laps = "_".join(f"{float(r[3][i]):.2f}" if bool(r[2][i]) else "fail" for r in runs)
        stem = f"{'_vs_'.join(a.tags)}_course{i}_{g}gates"
        path = os.path.join(a.out, f"{stem}_laps_{laps}.mp4")
        if not os.path.exists(path):
            side([video._frames(traj(k, i, label(k, i)), 50, 1.0, a.W, a.H, a.device) for k in range(len(runs))], path)
            made.append(dict(file=path, course=i, kind="side_by_side", laps=laps, tags=a.tags))
            print("wrote", path, flush=True)
        lo, hi = min(int(x[i]), int(U[i])), max(int(x[i]) + 2, int(U[i]) + 1)
        path = os.path.join(a.out, f"{stem}_elements_SLOWMO_0.25x.mp4")
        if not os.path.exists(path):
            frames = []
            for k in range(len(runs)):
                gp, live = runs[k][0]["gates_passed"].cpu(), runs[k][0]["live"].cpu()
                step = lambda j: int(((gp[:, i] >= j) & live[:, i]).float().argmax())
                s0 = max(0, step(lo) - 100)
                s1 = step(hi + 1) + 100 if bool(((gp[:, i] >= hi + 1) & live[:, i]).any()) else int(live[:, i].sum()) + 1
                f = traj(k, i, f"{label(k, i)} | elements, 0.25x")
                for key in ("pos", "quat", "vel", "action", "gates_passed"):
                    f[key] = f[key][s0:s1]
                frames.append(video._frames(f, 50, 4.0, a.W, a.H, a.device))
            side(frames, path)
            made.append(dict(file=path, course=i, kind="slowmo_side_by_side", tags=a.tags))
            print("wrote", path, flush=True)
    with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(dict(m, ckpts=a.ckpts, seed=a.seed)) + "\n")
