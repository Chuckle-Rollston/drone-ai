"""Speed on long courses with a three-gate power loop AND a split-S on the same course (overnight 23-24 Dec 2026, runs fs*).

    python scripts/fast_eval.py --make-testset                          # results/fast/fast.pt (never overwritten)
    python scripts/fast_eval.py CKPT [CKPT ...] --sets fast split pl3 --seeds 11 12 --device mps [--out results/fast/eval.jsonl]

Test set "fast": 1024 generator-1 courses, CPU, seed 2031, full difficulty, dense obstacles (5 + 2 slots per leg, density classes
normal 25 % / dense 75 %), route margins 0.7 / 0.35 m; 3-12 gates drawn, then one three-gate power loop (pl3: +2 gates) and one
split-S (+1 gate) on every course (TrackCfg.split_pl3, split_room, max_gates 15; courses without both are dropped), so 7-15 gates.
Also runs on results/split/split.pt ("split") and results/pl3/pl3.pt ("pl3").

Reported per (checkpoint, set, seed): success, crash, miss, lap, s per gate, average and top speed, failure reasons; per element
(pl3 = gates x, x+1, x+2; split = U, L): reached (passed x / U), completion rate (also passed x+2 / L), and on completed elements
the time from passing x to passing x+2 (from U to L), plus the span from the gate before to the gate after (x-1 .. x+3, U-1 .. L+1)
where those exist, mean and median, in seconds.
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg, TrackState, pl3_legs, split_legs

DIR = "results/fast"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, pl3_share=1.0, split_share=1.0, split_pl3=True,
           split_tries=8, max_gates=15, pl3_room=True, split_room=True, density_mix=(0.0, 0.0, 0.25, 0.75))
SETS = {"fast": "results/fast/fast.pt", "split": "results/split/split.pt", "pl3": "results/pl3/pl3.pt"}


def make_testset(n=1024, seed=2031):
    os.makedirs(DIR, exist_ok=True)
    p = SETS["fast"]
    assert not os.path.exists(p), "test set exists"
    m = n + 512
    t = Track(m, "cpu", TrackCfg(**GEN), seed=seed)
    t.reset(torch.ones(m, dtype=torch.bool), torch.ones(m))
    st = t.state
    sp = split_legs(st)
    both = (pl3_legs(st) & ~sp).any(1) & sp.any(1)
    keep = torch.nonzero(both)[:, 0][:n]
    assert len(keep) == n, f"only {len(keep)} courses with both elements"
    st = TrackState(**{k: v[keep].clone() for k, v in vars(st).items()})
    torch.save(dict(state=vars(st), cfg=GEN, seed=seed, kind="fast"), p)
    x, U = elements(st)
    print(f"{p}: {n} courses, gates {st.n_gates.min().item()}-{st.n_gates.max().item()} (mean {st.n_gates.float().mean():.1f}); "
          f"split-S before the loop {int((U < x).sum())}, after {int((U > x).sum())}; "
          f"obstacles on {(st.cyl_on.sum(1) + st.box_on.sum(1)).float().mean():.1f} per course")


def elements(st):
    """(x, U): column of the loop's gate x and of the split-S's upper gate U (-1 where the course has none)."""
    sp = split_legs(st)
    el = pl3_legs(st) & ~sp
    x = torch.where(el.any(1), el.float().argmax(1) - 1, -1)
    U = torch.where(sp.any(1), sp.float().argmax(1) - 1, -1)
    return x, U


def load(kind):
    return TrackState(**torch.load(SETS[kind], weights_only=False)["state"])


def run(ckpt, kind, seed, device):
    from dronerl.policies import load_policy
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    numbers = False
    if ck.get("kind") == "student" and ck["hp"].get("arch") in ("mem", "count"):     # camera students: as in split_eval / s2f_compare
        from dronerl.student import GateLights, student_policy                      # (observation window, near objects, LEDs, numbers)
        pol, numbers = student_policy(ckpt, device, window=True, near=(10, 4), leds=GateLights()), True
    else:
        pol = load_policy(ckpt, device)
    st = load(kind)
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate",
                             "avg_top_speed", "max_top_speed")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    g = tr["gates_passed"].long()                                  # (T,N) gates passed before each step
    live = tr["live"]
    T, N = g.shape
    dt = env.cfg.dt
    n = st.n_gates.long()
    # step at which gate j was passed: the first t with g[t] > j (the log is taken before each step: +1 step, the same for all gates)
    tpass = lambda j: torch.where((g > j[None]).any(0), (g > j[None]).float().argmax(0).float() * dt, float("nan"))
    lastg = tpass(n - 1)
    sp = torch.linalg.vector_norm(tr["vel"], dim=-1)               # (T,N)
    before = (torch.arange(T)[:, None].float() * dt < lastg[None]) & live
    vavg = (sp * before).sum(0) / before.sum(0).clamp(min=1)
    out["avg_speed_success"] = round(float(vavg[ok].mean()), 3) if ok.any() else None
    out["top_speed_success"] = round(float(sp.masked_fill(~live, 0).amax(0)[ok].mean()), 3) if ok.any() else None
    x, U = elements(st)
    got = tr["gates"].long()
    stat = lambda v: dict(n=int(v.numel()), mean=round(float(v.mean()), 4), median=round(float(v.median()), 4)) if v.numel() else dict(n=0)
    for name, a, k in (("pl3", x, 2), ("split", U, 1)):
        has = a >= 0
        if not has.any():
            continue
        reached = has & (got >= a + 1)
        done = has & (got >= a + k + 1)
        core = tpass(a + k) - tpass(a)
        lo, hi = a - 1, a + k + 1
        span_ok = done & (lo >= 0) & (hi < n) & (got >= hi + 1)
        span = tpass(hi) - tpass(lo.clamp(min=0))
        e = dict(courses=int(has.sum()), reached=int(reached.sum()),
                 rate=round(float(done.sum() / reached.sum().clamp(min=1)), 4), time=stat(core[done]), span=stat(span[span_ok]))
        inside = reached & ~done & ~ok
        rs = tr["reason"][inside]
        e["fail_reasons"] = {Reason(int(q)).name: int(c) for q, c in zip(*torch.unique(rs, return_counts=True))}
        # the same elements on successful flights only (comparable between pilots that finish)
        e["time_success"] = stat(core[done & ok])
        out[name] = e
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testset", action="store_true")
    p.add_argument("--sets", nargs="*", default=["fast"])
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testset:
        make_testset()
    for ck in a.checkpoints:
        for kind in a.sets:
            for s in a.seeds:
                t = time.time()
                row = dict(checkpoint=ck, set=kind, seed=s, machine=platform.node(), device=a.device, **run(ck, kind, s, a.device))
                row["seconds"] = round(time.time() - t)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
