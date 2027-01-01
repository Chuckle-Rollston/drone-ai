"""Clips of a teacher on the hard test set (results/hard/hard.pt). Never overwrites a file.

    python scripts/hard_media.py --ckpt CKPT --tag NAME --out media/hard_courses [--seed 11]

Flies every hard-set course once (route policies with the live route, replan 20, on moving courses) and picks four: a multi-loop
course (3 loops where one succeeded), a hairpin course, a moving-obstacle course and a course of 20+ gates. In each category it takes
the successful flight with the median lap (or, with no success, the flight that passed the most gates). Per course: the whole flight in
real time, and every element section (multi-loop, three-gate loop, split-S, hairpin: 1 s before its first gate to 1 s after its last)
at 0.25x. Writes clips.jsonl and README.md (appended) in --out.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hard_eval import load, tags
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, element_runs, hairpin_legs, split_legs
from dronerl import video

DT = 0.01

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default="media/hard_courses")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = load("hard")
    n = len(st.n_gates)
    tg = tags(st)
    pol = load_policy(a.ckpt, a.device)
    if getattr(pol, "env_overrides", None):
        pol.env_overrides["route_replan"] = 20
    r, tr, env, ok, lap = evaluate(pol, n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=True), record=True)
    print(f"{a.ckpt}: success {r['success_rate']:.3f}, s/gate {r['s_per_gate']:.3f}", flush=True)
    got = tr["gates"].long()
    x, last, L = element_runs(st)
    sp, hp = split_legs(st), hairpin_legs(st)
    U = torch.where(sp.any(1), sp.float().argmax(1) - 1, -1)
    A = torch.where(hp.any(1), hp.float().argmax(1) - 1, -1)
    cats = [("multiloop", (L == 3) & ok, L >= 2), ("hairpin", tg["hairpin"] & ok, tg["hairpin"]),
            ("moving", tg["moving"] & ok, tg["moving"]), ("20gates", (st.n_gates >= 20) & ok, st.n_gates >= 20)]
    picks, used = [], set()
    for name, good, anyc in cats:
        idx = [i for i in torch.nonzero(good & ~torch.isin(torch.arange(n), torch.tensor(sorted(used) or [-1]))).flatten().tolist()]
        if idx:
            idx.sort(key=lambda i: float(lap[i]))
            i = idx[len(idx) // 2]
        else:
            cand = torch.nonzero(anyc).flatten().tolist()
            if not cand:
                continue
            i = max(cand, key=lambda j: int(got[j]))
        used.add(i)
        picks.append((name, i))
    gp, live = tr["gates_passed"].cpu(), tr["live"].cpu()
    made = []
    for name, i in picks:
        g = int(st.n_gates[i])
        res = f"lap{float(lap[i]):.2f}s" if bool(ok[i]) else f"FAIL_{int(got[i])}of{g}gates"
        stem = f"{a.tag}_{name}_course{i}_{g}gates_{res}"
        els = []
        if int(L[i]) >= 1:
            els.append(("multi-loop" if int(L[i]) >= 2 else "power loop", int(x[i]), int(last[i])))
        if int(U[i]) >= 0:
            els.append(("split-S", int(U[i]), int(U[i]) + 1))
        if int(A[i]) >= 0:
            els.append(("hairpin", int(A[i]), int(A[i]) + 1))
        desc = ", ".join(e[0] for e in els) or "no element"
        mv = " moving obstacles," if bool(tg["moving"][i]) else ""
        path = os.path.join(a.out, stem + ".mp4")
        if not os.path.exists(path):
            f = flight(tr, env, i, f"{a.tag}: {g} gates,{mv} {desc}; " + (f"lap {float(lap[i]):.2f} s" if bool(ok[i]) else "failed"))
            f["leds"] = True
            video.write_replay(f, path, device=a.device)
            made.append(dict(file=path, course=i, kind="full", category=name, success=bool(ok[i]), lap=float(lap[i]), gates=g, elements=desc))
            print("wrote", path, flush=True)
        for ename, lo, hi in els:
            if int(got[i]) < lo + 1:
                continue
            step = lambda j: int(((gp[:, i] >= j) & live[:, i]).float().argmax()) if bool(((gp[:, i] >= j) & live[:, i]).any()) else int(live[:, i].sum())
            s0, s1 = max(0, step(lo) - 100), min(int(live[:, i].sum()), step(hi + 1) + 100)
            path = os.path.join(a.out, f"{stem}_{ename.replace(' ', '_')}_gates{lo + 1}-{hi + 1}_SLOWMO_0.25x.mp4")
            if os.path.exists(path):
                continue
            f = flight(tr, env, i, f"{a.tag}: {ename} (gates {lo + 1}-{hi + 1}), 0.25x speed")
            f["leds"] = True
            for k in ("pos", "quat", "vel", "action", "gates_passed"):
                f[k] = f[k][s0:s1]
            video.write_replay(f, path, slowmo=4.0, device=a.device)
            made.append(dict(file=path, course=i, kind="slowmo", category=name, element=ename, window_s=[s0 * DT, s1 * DT]))
            print("wrote", path, flush=True)
    with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(dict(m, ckpt=a.ckpt, seed=a.seed)) + "\n")
    with open(os.path.join(a.out, "README.md"), "a") as fh:
        fh.write(f"\n## {a.tag} ({a.ckpt}), hard test set results/hard/hard.pt, seed {a.seed}\n\n"
                 f"Whole set: success {r['success_rate'] * 100:.1f} %, {r['s_per_gate']:.3f} s per gate (successful flights).\n\n"
                 "| clip | course | result |\n|---|---|---|\n")
        for m in made:
            res = (f"lap {m['lap']:.2f} s" if m.get("success") else "failed") if m["kind"] == "full" else f"{m['element']}, 0.25x"
            fh.write(f"| {os.path.basename(m['file'])} | {m['course']} ({m['category']}) | {res} |\n")
