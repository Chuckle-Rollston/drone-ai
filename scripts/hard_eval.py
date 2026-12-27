"""Hard courses (24 Dec 2026): multi-loop power loops, 180-degree hairpins, moving obstacles, 15-20-gate tracks, with the
three-gate loop and the split-S.

    python scripts/hard_eval.py --make-testsets                     # results/hard/{hard,mloop,hairpin,moving,long}.pt (never overwritten)
    python scripts/hard_eval.py CKPT [CKPT ...] --sets hard mloop hairpin moving long fast split pl3 --seeds 11 12 [--out FILE]

Test sets (generator 1, CPU, full difficulty, 5 + 2 obstacle slots per leg, density normal 25 % / dense 75 % unless noted, route
margins 0.7 / 0.35 m, 28 gate columns):
  hard     1024 courses: 768 static ones with a loop element on every course (three-gate loop 35 %, else a multi-loop of 2-3 loops),
           a split-S on ~80 % and a hairpin on ~70 % where they fit, 35 % of them 15-20 base gates (else 3-12); and 256 courses whose
           obstacles move (move_share 1; no elements: the generator gives none to moving courses), 35 % of them 15-20 gates.
  mloop    512 courses, 3-12 base gates, every one with a multi-loop (2-3 loops).
  hairpin  512 courses, 3-12 base gates, every one with a hairpin.
  moving   512 courses, 3-12 gates, obstacles moving (density normal 50 % / dense 50 %, as gen_suite's moving tier but dense).
  long     512 courses, 15-20 base gates, every one with a three-gate loop and a split-S (the fast set, longer).
  fast / split / pl3: results/fast/fast.pt, results/split/split.pt, results/pl3/pl3.pt (scripts/fast_eval.py).
Policies that observe the reference route are flown with the live route (EnvCfg.route_replan 20) on sets with moving obstacles,
so that the route follows the obstacles (AGENTS.md "Moving obstacles need a live route"); static legs keep the layout's route.

Reported per (checkpoint, set, seed): success, crash, miss, lap, s per gate, average and top speed on successful flights, failure
reasons, success by category (moving, long = 15+ base gates, with each element); per element (pl3 x -> x+2, mloop x -> last bottom
gate, split U -> L, hairpin A -> B): courses, reached, completion rate, time on completed elements (mean / median) and on successful
flights, and the failure reasons inside the element.
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import (MovingTrackState, Track, TrackCfg, TrackState, as_moving, element_runs, hairpin_legs, pad_state,
                           split_legs)

DIR = "results/hard"
G = 28
BASE = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=G, pl3_room=True, mloop_room=True,
            split_room=True, hp_room=True, gates_hi=12, density_mix=(0.0, 0.0, 0.25, 0.75), split_pl3=True, split_tries=8, hp_tries=8)
SETS = {k: f"{DIR}/{k}.pt" for k in ("hard", "mloop", "hairpin", "moving", "long")}
SETS.update(fast="results/fast/fast.pt", split="results/split/split.pt", pl3="results/pl3/pl3.pt")


def _draw(m, seed, keep=None, **kw):
    cfg = TrackCfg(**{**BASE, **kw})
    t = Track(8, "cpu", cfg, seed=seed)
    st = t.sample(torch.ones(m))
    if keep is not None:
        idx = torch.nonzero(keep(st))[:, 0]
        st = type(st)(**{k: v[idx].clone() for k, v in vars(st).items()})
    return st, cfg


def _take(st, n):
    assert len(st.n_gates) >= n, f"only {len(st.n_gates)} courses"
    return type(st)(**{k: v[:n].clone() for k, v in vars(st).items()})


def _cat(parts):
    parts = [pad_state(p, G) for p in parts]
    if any(isinstance(p, MovingTrackState) for p in parts):
        parts = [as_moving(p) for p in parts]
    return type(parts[0])(**{k: torch.cat([getattr(p, k) for p in parts]) for k in vars(parts[0])})


def tags(st):
    """Per course: moving, base gates (n minus the elements' new gates), loops (0 none, 1 three-gate, 2-3 multi), split, hairpin."""
    x, last, L = element_runs(st)
    sp, hp = split_legs(st).any(1), hairpin_legs(st).any(1)
    mv = (st.cyl_mv[..., :2].abs().flatten(1).amax(1) > 0) | (st.box_mv[..., :2].abs().flatten(1).amax(1) > 0) \
        if isinstance(st, MovingTrackState) else torch.zeros_like(sp)
    base = st.n_gates - 2 * L - sp.long() - hp.long()
    return dict(moving=mv, base_gates=base, loops=L, split=sp, hairpin=hp)


def make_testsets():
    os.makedirs(DIR, exist_ok=True)
    specs = {
        "hard": 2041, "mloop": 2042, "hairpin": 2043, "moving": 2044, "long": 2045}
    for kind, seed in specs.items():
        p = SETS[kind]
        if os.path.exists(p):
            print(p, "exists; kept")
            continue
        t0 = time.time()
        if kind == "hard":
            a, _ = _draw(1100, seed, keep=lambda s: element_runs(s)[2] > 0, pl3_share=0.35, mloop_share=1.0, split_share=0.8,
                         hp_share=0.8, long_share=0.35)
            b, _ = _draw(256, seed + 100, move_share=1.0, long_share=0.35)
            st = _cat([_take(a, 768), b])
        elif kind == "mloop":
            st = _take(_draw(700, seed, keep=lambda s: element_runs(s)[2] >= 2, mloop_share=1.0)[0], 512)
        elif kind == "hairpin":
            st = _take(_draw(800, seed, keep=lambda s: hairpin_legs(s).any(1), hp_share=1.0)[0], 512)
        elif kind == "moving":
            st = _draw(512, seed, move_share=1.0, density_mix=(0.0, 0.0, 0.5, 0.5))[0]
        else:
            st = _take(_draw(800, seed, keep=lambda s: (element_runs(s)[2] == 1) & split_legs(s).any(1), pl3_share=1.0,
                             split_share=1.0, long_share=1.0)[0], 512)
        tg = tags(st)
        torch.save(dict(state=vars(st), moving=isinstance(st, MovingTrackState), cfg=BASE, seed=seed, kind=kind), p)
        print(f"{p}: {len(st.n_gates)} courses in {time.time() - t0:.0f} s; gates {int(st.n_gates.min())}-{int(st.n_gates.max())} "
              f"(mean {st.n_gates.float().mean():.1f}); base gates >= 15: {int((tg['base_gates'] >= 15).sum())}; moving {int(tg['moving'].sum())}; "
              f"three-gate loops {int((tg['loops'] == 1).sum())}, multi-loops {int((tg['loops'] >= 2).sum())} "
              f"(3 loops {int((tg['loops'] == 3).sum())}); split-S {int(tg['split'].sum())}; hairpins {int(tg['hairpin'].sum())}; "
              f"obstacles {(st.cyl_on.sum(1) + st.box_on.sum(1)).float().mean():.1f} per course", flush=True)


def load(kind):
    d = torch.load(SETS[kind], weights_only=False)
    return (MovingTrackState if d.get("moving") else TrackState)(**d["state"])



def load_any(ckpt, device):
    """Teacher -> (load_policy, False). Camera students (MemStudent / CountStudent) -> flown as in split_eval / s2f_compare:
    observation window, nearest 10 cylinders / 4 boxes, GateLights, numbered gates (returns numbers=True)."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("kind") == "student" and ck["hp"].get("arch") in ("mem", "count"):
        from dronerl.student import GateLights, student_policy
        return student_policy(ckpt, device, window=True, near=(10, 4), leds=GateLights()), True
    from dronerl.policies import load_policy
    return load_policy(ckpt, device), False

def run(ckpt, kind, seed, device, replan=20):
    pol, numbers = load_any(ckpt, device)
    st = load(kind)
    tg = tags(st)
    ov = getattr(pol, "env_overrides", None)
    if ov and isinstance(st, MovingTrackState) and bool(tg["moving"].any()):
        ov["route_replan"] = replan
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True,
                                   params=getattr(pol, "params", None))
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate",
                             "avg_top_speed", "max_top_speed")}
    out["route_replan"] = (ov or {}).get("route_replan", 0)
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    g = tr["gates_passed"].long()
    live = tr["live"]
    T, N = g.shape
    dt = env.cfg.dt
    n = st.n_gates.long()
    tpass = lambda j: torch.where((g > j[None]).any(0), (g > j[None]).float().argmax(0).float() * dt, float("nan"))
    lastg = tpass(n - 1)
    spd = torch.linalg.vector_norm(tr["vel"], dim=-1)
    before = (torch.arange(T)[:, None].float() * dt < lastg[None]) & live
    vavg = (spd * before).sum(0) / before.sum(0).clamp(min=1)
    out["avg_speed_success"] = round(float(vavg[ok].mean()), 3) if ok.any() else None
    out["top_speed_success"] = round(float(spd.masked_fill(~live, 0).amax(0)[ok].mean()), 3) if ok.any() else None
    spg = torch.where(ok, lap / n.float(), float("nan"))
    cat = dict(all=torch.ones_like(ok), moving=tg["moving"], static=~tg["moving"], long=tg["base_gates"] >= 15,
               short=tg["base_gates"] < 15, pl3=tg["loops"] == 1, mloop=tg["loops"] >= 2, split=tg["split"], hairpin=tg["hairpin"])
    out["by_category"] = {k: dict(n=int(m.sum()), success=round(float(ok[m].float().mean()), 4),
                                  s_per_gate=round(float(spg[m & ok].mean()), 4) if (m & ok).any() else None)
                          for k, m in cat.items() if m.any()}
    x, last, L = element_runs(st)
    sp, hp = split_legs(st), hairpin_legs(st)
    U = torch.where(sp.any(1), sp.float().argmax(1) - 1, -1)
    A = torch.where(hp.any(1), hp.float().argmax(1) - 1, -1)
    got = tr["gates"].long()
    stat = lambda v: dict(n=int(v.numel()), mean=round(float(v.mean()), 4), median=round(float(v.median()), 4)) if v.numel() else dict(n=0)
    for name, a, b, sel in (("pl3", x, last, L == 1), ("mloop", x, last, L >= 2), ("split", U, U + 1, U >= 0), ("hairpin", A, A + 1, A >= 0)):
        has = sel & (a >= 0)
        if not has.any():
            continue
        reached = has & (got >= a + 1)
        done = has & (got >= b + 1)
        core = tpass(b) - tpass(a.clamp(min=0))
        e = dict(courses=int(has.sum()), reached=int(reached.sum()), rate=round(float(done.sum() / reached.sum().clamp(min=1)), 4),
                 time=stat(core[done]), time_success=stat(core[done & ok]))
        if name == "mloop":
            e["by_loops"] = {int(l): dict(courses=int((has & (L == l)).sum()),
                                          rate=round(float((done & (L == l)).sum() / (reached & (L == l)).sum().clamp(min=1)), 4),
                                          time=stat(core[done & (L == l)])) for l in L[has].unique().tolist()}
        rs = tr["reason"][reached & ~done & ~ok]
        e["fail_reasons"] = {Reason(int(q)).name: int(c) for q, c in zip(*torch.unique(rs, return_counts=True))}
        out[name] = e
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testsets", action="store_true")
    p.add_argument("--sets", nargs="*", default=["hard"])
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--replan", type=int, default=20)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testsets:
        make_testsets()
    for ck in a.checkpoints:
        for kind in a.sets:
            for s in a.seeds:
                t = time.time()
                row = dict(checkpoint=ck, set=kind, seed=s, machine=platform.node(), device=a.device, **run(ck, kind, s, a.device, a.replan))
                row["seconds"] = round(time.time() - t)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
