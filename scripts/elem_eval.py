"""New course elements (24 Dec 2026): loop-de-loop, horizontal gates, bobbing blocks + more moving obstacles, sliding gates, and a
mixed "everything" set. Same output format as scripts/hard_eval.py (and it also runs hard_eval's sets).

    python scripts/elem_eval.py --make-testsets             # results/elements/{ldl,hgate,movers,mgate,everything}.pt (never overwritten)
    python scripts/elem_eval.py CKPT [CKPT ...] --sets ldl hgate movers mgate everything [hard fast ...] --seeds 11 12 [--out FILE]

Test sets (generator 1, CPU, full difficulty, 5 + 2 obstacle slots per leg, density normal 25 % / dense 75 % unless noted, route
margins 0.7 / 0.35 m, 28 gate columns):
  ldl         512 courses, 3-12 base gates, each with one loop-de-loop (radius 1.6-2.8 m, drift 1.92-3 m sideways, 0-1.5 m forward).
  hgate       512 courses, 3-12 base gates, each with 1-2 horizontal gates (half climbing, half diving).
  movers      512 courses, 3-12 gates, obstacles moving in plan (move_share 1, move_frac 0.6) and every floating box that does not
              move in plan bobbing up and down (vmove_frac 1).
  mgate       512 courses, 3-12 gates, static obstacles, sliding gates (mg_gates 0.5: about half the ordinary gates; 40 % up and down).
  everything  1024 courses: loop-de-loop 35 %, horizontal gates 35 %, multi-loop 30 %, three-gate loop 30 %, split-S 50 %, hairpin
              30 %, bobbing blocks 50 %, sliding gates 40 %, obstacles moving in plan 20 % (no elements there), 20 % with 15-20
              base gates, where each fits.
Policies that observe the reference route are flown with the live route (EnvCfg.route_replan 20) on every set with motion of any kind.

Per (checkpoint, set, seed), besides hard_eval's numbers: per element ldl (G1 -> G5: completion and time, failure reasons), hgate
(per horizontal gate reached / passed, climbing and diving apart), mgate (per sliding gate reached / passed, sideways and up-down
apart), and success by category (ldl, hgate, mgate, bobbing, moving).
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import (MovingTrackState, Track, TrackCfg, TrackState, as_moving, element_runs, hairpin_legs, hgates,
                           ldl_first, pad_state, split_legs)
import hard_eval

DIR = "results/elements"
G = 28
BASE = dict(hard_eval.BASE, ldl_room=True)
SETS = {k: f"{DIR}/{k}.pt" for k in ("ldl", "hgate", "movers", "mgate", "everything", "hgate2", "everything2", "hgdive", "movers_hard", "mgate_hard")}
# hgate2 / everything2 (25 Dec): as hgate / everything, drawn with the version-2 horizontal gates (coursegen.add_hgate); the version-1
# sets stay as they were for the el1 comparisons
ALL_SETS = dict(hard_eval.SETS, **SETS)


def _draw(m, seed, keep=None, **kw):
    cfg = TrackCfg(**{**BASE, **kw})
    t = Track(8, "cpu", cfg, seed=seed)
    st = t.sample(torch.ones(m))
    if keep is not None:
        idx = torch.nonzero(keep(st))[:, 0]
        st = type(st)(**{k: v[idx].clone() for k, v in vars(st).items()})
    return st


def _take(st, n):
    assert len(st.n_gates) >= n, f"only {len(st.n_gates)} courses"
    return type(st)(**{k: v[:n].clone() for k, v in vars(st).items()})


def tags(st):
    t = hard_eval.tags(st)
    mv = isinstance(st, MovingTrackState)
    hg = hgates(st)
    t.update(ldl=ldl_first(st) >= 0, hgate=hg.any(1),
             bobbing=(st.box_zmv[..., 0] != 0).any(1) & st.box_on.any(1) if mv else torch.zeros_like(t["split"]),
             mgate=(st.gate_mv[..., :3] != 0).any(-1).any(1) if mv else torch.zeros_like(t["split"]))
    t["base_gates"] = t["base_gates"] - 4 * t["ldl"].long()
    t["any_motion"] = t["moving"] | t["bobbing"] | t["mgate"]
    return t


def make_testsets():
    os.makedirs(DIR, exist_ok=True)
    specs = {"ldl": 2051, "hgate": 2052, "movers": 2053, "mgate": 2054, "everything": 2055, "hgate2": 2056, "everything2": 2057, "hgdive": 2058, "movers_hard": 2059, "mgate_hard": 2060}
    for kind, seed in specs.items():
        p = SETS[kind]
        if os.path.exists(p):
            print(p, "exists; kept")
            continue
        t0 = time.time()
        if kind == "ldl":
            st = _take(_draw(700, seed, keep=lambda s: ldl_first(s) >= 0, ldl_share=1.0), 512)
        elif kind in ("hgate", "hgate2"):
            st = _take(_draw(700, seed, keep=lambda s: hgates(s).any(1), hg_share=1.0, hg_gates=0.35), 512)
        elif kind == "hgdive":      # 25 Dec: dive test set; diving preferred (hg_climb 0), only courses with a diving horizontal gate
            st = _take(_draw(4000, seed, keep=lambda s: (hgates(s) & (s.gate_pitch < 0)).any(1), hg_share=1.0, hg_gates=0.6, hg_climb=0.0), 512)
        elif kind == "movers_hard":     # 25 Dec: harder movers tier: every obstacle moves (plan or bobbing), faster, farther
            st = _draw(512, seed, move_share=1.0, move_frac=1.0, move_speed=(1.0, 2.0), move_amp=(1.5, 3.5), vmove_share=1.0, vmove_frac=1.0,
                       vmove_amp=(0.8, 1.8), vmove_speed=(1.0, 2.0))
        elif kind == "mgate_hard":      # 25 Dec: harder sliding gates: more of them, longer travel, shorter period
            st = _take(_draw(640, seed, keep=lambda s: (s.gate_mv[..., :3] != 0).any(-1).any(1), mg_share=1.0, mg_gates=0.7,
                             mg_travel=(1.5, 3.0), mg_period=(1.5, 3.5)), 512)
        elif kind == "movers":
            st = _draw(512, seed, move_share=1.0, move_frac=0.6, vmove_share=1.0, vmove_frac=1.0)
        elif kind == "mgate":
            st = _take(_draw(640, seed, keep=lambda s: (s.gate_mv[..., :3] != 0).any(-1).any(1), mg_share=1.0, mg_gates=0.5), 512)
        else:
            st = _take(_draw(1100, seed, ldl_share=0.35, hg_share=0.35, mloop_share=0.3, pl3_share=0.3, split_share=0.5, split_pl3=True,
                             hp_share=0.3, vmove_share=0.5, mg_share=0.4, move_share=0.2, long_share=0.2), 1024)
        st = pad_state(as_moving(st), G)
        tg = tags(st)
        torch.save(dict(state=vars(st), moving=True, cfg=BASE, seed=seed, kind=kind), p)
        print(f"{p}: {len(st.n_gates)} courses in {time.time() - t0:.0f} s; gates {int(st.n_gates.min())}-{int(st.n_gates.max())} "
              f"(mean {st.n_gates.float().mean():.1f}); ldl {int(tg['ldl'].sum())}; hgate courses {int(tg['hgate'].sum())} "
              f"({int(hgates(st).sum())} gates, climbing {int((hgates(st) & (st.gate_pitch > 0)).sum())}); moving {int(tg['moving'].sum())}; "
              f"bobbing {int(tg['bobbing'].sum())}; sliding-gate courses {int(tg['mgate'].sum())} "
              f"({int((st.gate_mv[..., :3] != 0).any(-1).sum())} gates); loops {int((tg['loops'] >= 1).sum())}; split {int(tg['split'].sum())}; "
              f"hairpin {int(tg['hairpin'].sum())}; base gates >= 15: {int((tg['base_gates'] >= 15).sum())}; "
              f"obstacles {(st.cyl_on.sum(1) + st.box_on.sum(1)).float().mean():.1f} per course", flush=True)


def load(kind):
    if kind in SETS:
        d = torch.load(SETS[kind], weights_only=False)
        return (MovingTrackState if d.get("moving") else TrackState)(**d["state"])
    return hard_eval.load(kind)


def run(ckpt, kind, seed, device, replan=20):
    from dronerl.policies import load_policy
    pol = load_policy(ckpt, device)
    st = load(kind)
    tg = tags(st)
    ov = getattr(pol, "env_overrides", None)
    if ov and bool(tg["any_motion"].any()):
        ov["route_replan"] = replan
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st), record=True,
                                   params=getattr(pol, "params", None))
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate",
                             "avg_top_speed", "max_top_speed")}
    out["route_replan"] = (ov or {}).get("route_replan", 0)
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    g = tr["gates_passed"].long()
    T, N = g.shape
    dt = env.cfg.dt
    n = st.n_gates.long()
    tpass = lambda j: torch.where((g > j[None]).any(0), (g > j[None]).float().argmax(0).float() * dt, float("nan"))
    spg = torch.where(ok, lap / n.float(), float("nan"))
    cat = dict(all=torch.ones_like(ok), long=tg["base_gates"] >= 15, pl3=tg["loops"] == 1, mloop=tg["loops"] >= 2, split=tg["split"],
               hairpin=tg["hairpin"], ldl=tg["ldl"], hgate=tg["hgate"], moving=tg["moving"], bobbing=tg["bobbing"], mgate=tg["mgate"],
               static=~tg["any_motion"])
    out["by_category"] = {k: dict(n=int(m.sum()), success=round(float(ok[m].float().mean()), 4),
                                  s_per_gate=round(float(spg[m & ok].mean()), 4) if (m & ok).any() else None)
                          for k, m in cat.items() if m.any()}
    got = tr["gates"].long()
    stat = lambda v: dict(n=int(v.numel()), mean=round(float(v.mean()), 4), median=round(float(v.median()), 4)) if v.numel() else dict(n=0)
    x, last, L = element_runs(st)
    sp, hp = split_legs(st), hairpin_legs(st)
    U = torch.where(sp.any(1), sp.float().argmax(1) - 1, -1)
    A = torch.where(hp.any(1), hp.float().argmax(1) - 1, -1)
    J = ldl_first(st)
    for name, a, b, sel in (("pl3", x, last, L == 1), ("mloop", x, last, L >= 2), ("split", U, U + 1, U >= 0),
                            ("hairpin", A, A + 1, A >= 0), ("ldl", J, J + 4, J >= 0)):
        has = sel & (a >= 0)
        if not has.any():
            continue
        reached = has & (got >= a + 1)
        done = has & (got >= b + 1)
        core = tpass(b) - tpass(a.clamp(min=0))
        e = dict(courses=int(has.sum()), reached=int(reached.sum()), rate=round(float(done.sum() / reached.sum().clamp(min=1)), 4),
                 time=stat(core[done]), time_success=stat(core[done & ok]))
        if name == "ldl":       # where inside the loop flights end: last gate passed (0 = G1 .. 3 = G4)
            stop = (got - a - 1).clamp(0, 4)
            e["stopped_after"] = {f"G{int(q) + 1}": int(c) for q, c in zip(*torch.unique(stop[reached & ~done], return_counts=True))}
        rs = tr["reason"][reached & ~done & ~ok]
        e["fail_reasons"] = {Reason(int(q)).name: int(c) for q, c in zip(*torch.unique(rs, return_counts=True))}
        out[name] = e
    # per gate: horizontal gates and sliding gates. reached = the flight got to the gate before it; passed = it got through
    col = torch.arange(st.gate_yaw.shape[1])[None]
    for name, mask, split_by in (("hgate", hgates(st), st.gate_pitch > 0),
                                 ("mgate", (st.gate_mv[..., :3] != 0).any(-1) if isinstance(st, MovingTrackState) else None,
                                  st.gate_mv[..., 2].abs() > 0 if isinstance(st, MovingTrackState) else None)):
        if mask is None or not mask.any():
            continue
        reached = mask & (got[:, None] >= col)
        passed = mask & (got[:, None] >= col + 1)
        e = dict(gates=int(mask.sum()), reached=int(reached.sum()), rate=round(float(passed.sum() / reached.sum().clamp(min=1)), 4))
        for lab, m in ((("climb", "dive") if name == "hgate" else ("updown", "sideways"))[0], split_by), \
                      ((("climb", "dive") if name == "hgate" else ("updown", "sideways"))[1], ~split_by):
            rr, pp = reached & m, passed & m
            e[lab] = dict(reached=int(rr.sum()), rate=round(float(pp.sum() / rr.sum().clamp(min=1)), 4))
        stuck = (reached & ~passed).any(1) & ~ok
        e["fail_reasons"] = {Reason(int(q)).name: int(c) for q, c in zip(*torch.unique(tr["reason"][stuck], return_counts=True))}
        out[name] = e
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testsets", action="store_true")
    p.add_argument("--sets", nargs="*", default=["everything"])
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
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
