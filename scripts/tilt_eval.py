"""Tilted gates: fixed test sets and evaluation (TrackCfg.tilt_*, dronerl/coursegen.add_tilt).

    python scripts/tilt_eval.py --make-testsets                 # results/tilt/testset_{0,10,20,30}.pt (never overwritten)
    python scripts/tilt_eval.py CKPT [CKPT ...] --seeds 11 12 --device mps [--out results/tilt/eval.jsonl]

Test sets: 512 generator-2 courses each (dense 5+2 slots per leg, full difficulty, route margins 0.7 / 0.35 m as l1z was
trained, original-sampler share 0), CPU, seed 2026. Every set has the same courses: tilts are drawn after everything else, so
sets 10, 20 and 30 differ only in the tilt angle (and in the height of a tilted gate where it had to be raised to keep its
lead line clear of the ground) and set 0 is the 30 deg set with every gate upright (same heights). On each course 60% of the gates before
the finish are tilted (tilt_gates 0.6), each with pitch only, roll only or both (a third each) of exactly +-10, 20 or 30 deg.

Each env flies one course once (evaluate()). Reported per (checkpoint, set, seed): success, crash, miss, timeout, lap time,
s per gate, gate pass rate, failure reasons; and per gate kind (tilted / upright, and pitch-only / roll-only / both) the pass
rate = flights that passed that gate / flights that reached it (a failure is charged to the gate being approached).
"""
import argparse, json, math, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg, TrackState

DIR = "results/tilt"
LEVELS = (10, 20, 30, 0)
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, ref_path=True, tilt_gates=0.6, tilt_fixed=True)


def path_of(level):
    return os.path.join(DIR, f"testset_{level}.pt")


def make_testsets(n=512, seed=2026):
    os.makedirs(DIR, exist_ok=True)
    for lv in LEVELS:
        p = path_of(lv)
        if os.path.exists(p):
            print(f"{p} exists, kept")
            continue
        if lv == 0:                         # the 30 deg courses with every gate upright (same heights)
            d = torch.load(path_of(30), weights_only=False)
            d["state"]["gate_pitch"] = torch.zeros_like(d["state"]["gate_pitch"])
            d["state"]["gate_roll"] = torch.zeros_like(d["state"]["gate_roll"])
            d["level"] = 0
            torch.save(d, p)
            print(f"{p}: the 30 deg set with every gate upright", flush=True)
            continue
        cfg = TrackCfg(**GEN, tilt_share=1.0, tilt_max_deg=float(lv))
        t = Track(n, "cpu", cfg, seed=seed)
        t.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
        st = t.state
        torch.save(dict(state={k: v.clone() for k, v in vars(st).items()}, ref=t.ref.clone(), cfg=GEN, level=lv, seed=seed,
                        rejected=t.gen_stats["last_rejected"]), p)
        tl = (st.gate_pitch != 0) | (st.gate_roll != 0)
        print(f"{p}: {n} courses, {int(st.n_gates.sum())} gates, {int(tl.sum())} tilted, rejected {t.gen_stats['last_rejected']}", flush=True)


def load(level):
    d = torch.load(path_of(level), weights_only=False)
    return TrackState(**d["state"]), d["ref"]


def gate_kinds(st):
    """(N,G) long: 0 upright, 1 pitch only, 2 roll only, 3 both."""
    p, r = st.gate_pitch != 0, st.gate_roll != 0
    return torch.where(p & r, 3, torch.where(p, 1, torch.where(r, 2, 0)))


def run(ckpt, level, seed, device):
    from dronerl.policies import load_policy
    pol = load_policy(ckpt, device)
    st, ref = load(level)
    n = len(st.n_gates)
    cfg = TrackCfg(layout=st, layout_ref=ref)
    r, tr, env, ok, lap = evaluate(pol, n, 1.0, device, seed, course_cfg=cfg, record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    # per gate kind: reached gate k (passed >= k gates), passed it (passed > k gates)
    got = tr["gates"].long()                                  # (N,) gates passed per flight
    G = st.gate_yaw.shape[1]
    k = torch.arange(G)[None]
    real = k < st.n_gates[:, None]
    reached, passed = (got[:, None] >= k) & real, (got[:, None] > k) & real
    kind = gate_kinds(st)
    names = ("upright", "pitch", "roll", "both")
    out["pass_by_kind"] = {nm: dict(reached=int(reached[kind == i].sum()), rate=round(float(passed[kind == i].sum() / reached[kind == i].sum().clamp(min=1)), 4))
                           for i, nm in enumerate(names)}
    tilted = kind > 0
    out["pass_tilted"] = round(float(passed[tilted].sum() / reached[tilted].sum().clamp(min=1)), 4)
    out["pass_upright"] = out["pass_by_kind"]["upright"]["rate"]
    fail = ~ok
    at = got.clamp(max=G - 1)
    out["fails_at_tilted"] = int((fail & tilted.gather(1, at[:, None])[:, 0] & (got < st.n_gates)).sum())
    out["fails"] = int(fail.sum())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testsets", action="store_true")
    p.add_argument("--levels", type=int, nargs="*", default=list(LEVELS))
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testsets:
        make_testsets()
    for ck in a.checkpoints:
        for lv in a.levels:
            for s in a.seeds:
                t = time.time()
                row = dict(checkpoint=ck, level=lv, seed=s, machine=platform.node(), device=a.device, **run(ck, lv, s, a.device))
                row["seconds"] = round(time.time() - t)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
