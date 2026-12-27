"""Preview clips of a teacher on multi-loop power loops (results/hard/mloop.pt), with a base beside it. Never overwrites a file.

    python scripts/mloop_preview.py --ckpt CKPT --tag NAME --base CKPT --base-tag NAME --out media/hard_courses_mloop_preview [--seed 11]

Flies all 512 courses once with both checkpoints (same seed, so the same disturbances) and picks a clean 2-loop success and a clean
3-loop success (the median lap among the successful flights with that many loops) and one failure inside the multi-loop. Per course:
the whole flight in real time, the multi-loop section (1 s before gate x to 1 s after the last bottom gate) at 0.25x, and a
side-by-side with the base (base left, real time). Writes README.md (appended) and clips.jsonl in --out.
"""
import argparse, itertools, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_eval import load
from dronerl.course import Reason
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, element_runs
from dronerl import video

DT = 0.01

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--base-tag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = load("mloop")
    n = len(st.n_gates)
    cc = TrackCfg(layout=st, numbers=True)
    runs = {}
    for name, ck in (("new", a.ckpt), ("base", a.base)):
        r, tr, env, ok, lap = evaluate(load_policy(ck, a.device), n, 1.0, a.device, a.seed, course_cfg=cc, record=True)
        runs[name] = (tr, env, ok, lap, tr["gates"].long())
        print(f"{name} {ck}: success {r['success_rate']:.3f}, s/gate {r['s_per_gate']:.3f}", flush=True)
    x, last, L = element_runs(st)
    tr, env, ok, lap, got = runs["new"]
    gp, live = tr["gates_passed"].cpu(), tr["live"].cpu()
    step = lambda i, j: int(((gp[:, i] >= j) & live[:, i]).float().argmax()) if bool(((gp[:, i] >= j) & live[:, i]).any()) else int(live[:, i].sum())
    picks = []
    for loops in (2, 3):
        idx = [i for i in range(n) if bool(ok[i]) and int(L[i]) == loops]
        if idx:
            idx.sort(key=lambda i: float(lap[i]))
            picks.append(("success", idx[len(idx) // 2]))
    fail = [i for i in range(n) if not bool(ok[i]) and int(got[i]) >= int(x[i]) + 1 and int(got[i]) < int(last[i]) + 1]
    if fail:
        fail.sort(key=lambda i: -int(L[i]))                      # prefer a 3-loop failure
        picks.append(("failure", fail[0]))
    made = []

    def traj(name, i, title):
        t, e = runs[name][0], runs[name][1]
        f = flight(t, e, i, title)
        f["leds"] = True
        return f

    for kind, i in picks:
        g, k, lst, nl = int(st.n_gates[i]), int(x[i]), int(last[i]), int(L[i])
        t_el = (step(i, lst + 1) - step(i, k + 1)) * DT if int(got[i]) >= lst + 1 else None
        res = f"lap{float(lap[i]):.2f}s" if bool(ok[i]) else f"FAIL_{Reason(int(runs['new'][0]['reason'][i])).name}_{int(got[i])}of{g}"
        stem = f"{a.tag}_{nl}loops_course{i}_{g}gates_{res}"
        okb, lapb, gotb = bool(runs["base"][2][i]), float(runs["base"][3][i]), int(runs["base"][4][i])
        info = dict(course=i, loops=nl, gates=g, gate_x=k + 1, last_gate=lst + 1, success=bool(ok[i]), lap=float(lap[i]) if bool(ok[i]) else None,
                    multiloop_time=t_el, gates_passed=int(got[i]), reason=Reason(int(runs["new"][0]["reason"][i])).name,
                    base_success=okb, base_lap=lapb if okb else None, base_gates_passed=gotb)
        out_t = f"lap {float(lap[i]):.2f} s" if bool(ok[i]) else f"failed after {int(got[i])} of {g} gates"
        path = os.path.join(a.out, stem + ".mp4")
        if not os.path.exists(path):
            video.write_replay(traj("new", i, f"{a.tag}: {g} gates, {nl}-loop power loop (gates {k + 1}-{lst + 1}); {out_t}"), path, device=a.device)
            made.append(dict(info, file=path, kind="real time"))
            print("wrote", path, flush=True)
        s0, s1 = max(0, step(i, k) - 100), min(int(live[:, i].sum()), step(i, lst + 1) + 100)
        path = os.path.join(a.out, stem + f"_multiloop_gates{k + 1}-{lst + 1}_SLOWMO_0.25x.mp4")
        if not os.path.exists(path):
            f = traj("new", i, f"{a.tag}: {nl}-loop power loop (gates {k + 1}-{lst + 1}), 0.25x speed")
            for key in ("pos", "quat", "vel", "action", "gates_passed"):
                f[key] = f[key][s0:s1]
            video.write_replay(f, path, slowmo=4.0, device=a.device)
            made.append(dict(info, file=path, kind="0.25x multi-loop section"))
            print("wrote", path, flush=True)
        bt = f"lap {lapb:.2f} s" if okb else f"failed after {gotb} of {g} gates"
        path = os.path.join(a.out, f"{stem}_vs_{a.base_tag}.mp4")
        if not os.path.exists(path):
            W, H = 960, 540
            fb = video._frames(traj("base", i, f"BASE {a.base_tag}: {bt}"), 50, 1.0, W, H, a.device)
            ff = video._frames(traj("new", i, f"{a.tag}: {out_t}"), 50, 1.0, W, H, a.device)
            lastf = [None, None]

            def both():
                for b, f in itertools.zip_longest(fb, ff):
                    lastf[0] = b if b is not None else lastf[0]
                    lastf[1] = f if f is not None else lastf[1]
                    yield np.concatenate([lastf[0], lastf[1]], 1)
            video._encode(both(), path, 50, (2 * W, H), crf=19)
            made.append(dict(info, file=path, kind=f"side by side with {a.base_tag} (left), real time"))
            print("wrote", path, flush=True)
    with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(dict(m, ckpt=a.ckpt, base=a.base, seed=a.seed)) + "\n")
    rd = os.path.join(a.out, "README.md")
    new = not os.path.exists(rd)
    with open(rd, "a") as fh:
        if new:
            fh.write("# Multi-loop power loops: preview\n\nThe three-gate power loop chained 2-3 times with separate gates (x, top 1 above "
                     "and flown backwards, bottom 1 beside x, top 2, bottom 2, ...), drifting sideways each loop. Courses from "
                     "results/hard/mloop.pt (512 courses; tilt2 worktree), teacher flights (privileged state). Preview while training "
                     "runs; the final clips go to media/hard_courses/.\n")
        fh.write(f"\n## {a.tag} (`{a.ckpt}`) vs {a.base_tag} (`{a.base}`), seed {a.seed}\n\n"
                 f"Whole mloop set: {a.tag} success {float(ok.float().mean()) * 100:.1f} %, {a.base_tag} "
                 f"{float(runs['base'][2].float().mean()) * 100:.1f} %.\n\n"
                 "| file | course | loops (gates) | outcome | multi-loop time | base outcome |\n|---|---|---|---|---|---|\n")
        for m in made:
            o = f"success, lap {m['lap']:.2f} s" if m["success"] else f"failed ({m['reason']}) after {m['gates_passed']} of {m['gates']} gates"
            b = f"success, lap {m['base_lap']:.2f} s" if m["base_success"] else f"failed after {m['base_gates_passed']} gates"
            tt = f"{m['multiloop_time']:.2f} s" if m["multiloop_time"] else "-"
            fh.write(f"| {os.path.basename(m['file'])} ({m['kind']}) | {m['course']} | {m['loops']} ({m['gate_x']}-{m['last_gate']}) | {o} | {tt} | {b} |\n")
    print("done", len(made), flush=True)
