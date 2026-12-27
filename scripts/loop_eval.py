"""Power loops: fixed test set and evaluation (TrackCfg.loop_share, dronerl/coursegen.add_loop, rules course.py POWER LOOP).

    python scripts/loop_eval.py --make-testsets                 # results/loops/{loops,control}.pt (never overwritten)
    python scripts/loop_eval.py CKPT [CKPT ...] --seeds 11 12 --device mps [--out results/loops/eval.jsonl]

Test set: 512 generator-2 courses (dense 5+2 slots per leg, full difficulty, route margins 0.7 / 0.35 m as l1z was trained, no
original-sampler share), CPU, seed 2027, each with one power loop (loop_share 1; courses drawn until 512 have one: a course with
all 12 gate columns used has no room for the repeat). Control: the same courses with the loop's repeat taken out again (the
loop leg removed, later gates and legs moved back one column; the looped gate keeps its lowered height and its footprint stays
clear), so the two sets differ only in the loop.

Reported per (checkpoint, set, seed): success, crash, miss, lap time, s per gate, failure reasons; on the loop set also
reached = flights that passed the looped gate once, looped = of those, flights that passed it the second time, and the failure
reasons of the flights that failed on the loop leg.
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg, TrackState, loop_legs, per_leg

DIR = "results/loops"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, loop_share=1.0)


def remove_loop(st):
    """The same courses without their loop leg (inverse of coursegen.add_loop's column shift)."""
    N, G = st.gate_yaw.shape
    C, B = per_leg(st)
    ll = loop_legs(st)
    has = ll.any(1)
    j = ll.float().argmax(1)
    col = torch.arange(G)[None].expand(N, -1)
    src = torch.where(has[:, None] & (col >= j[:, None]), (col + 1).clamp(max=G - 1), col)
    gone = has[:, None] & (col == G - 1)                                     # the last column has nothing to take: switched off

    def per_slot(per):
        sl = torch.arange(G * per)[None].expand(N, -1)
        leg = sl // per
        return src.gather(1, leg) * per + sl % per, gone.gather(1, leg)

    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_") or name.startswith("box_"):
            idx, dead = per_slot(C if name.startswith("cyl_") else B)
        elif name.startswith("gate_") or name in ("mate", "decoy_num"):
            idx, dead = src, None
        else:
            out[name] = x
            continue
        y = x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))
        if dead is not None and name in ("cyl_on", "box_on"):
            y = y & ~dead
        out[name] = y
    out["n_gates"] = st.n_gates - has.long()
    out["gate_last"] = (torch.arange(G)[None] == out["n_gates"][:, None] - 1).float()
    gp = out["gate_pos"]
    out["gate_pos"] = torch.where((torch.arange(G)[None] >= out["n_gates"][:, None])[..., None], torch.tensor([0.0, 0.0, -500.0]), gp)
    return TrackState(**out)


def make_testsets(n=512, seed=2027):
    os.makedirs(DIR, exist_ok=True)
    p, pc = os.path.join(DIR, "loops.pt"), os.path.join(DIR, "control.pt")
    assert not os.path.exists(p) and not os.path.exists(pc), "test sets exist"
    t = Track(n + 256, "cpu", TrackCfg(**GEN), seed=seed)
    t.reset(torch.ones(n + 256, dtype=torch.bool), torch.ones(n + 256))
    st = t.state
    keep = torch.nonzero(loop_legs(st).any(1))[:, 0][:n]
    assert len(keep) == n, f"only {len(keep)} courses with a loop"
    st = TrackState(**{k: v[keep].clone() for k, v in vars(st).items()})
    torch.save(dict(state=vars(st), cfg=GEN, seed=seed, kind="loops"), p)
    ctl = remove_loop(st)
    torch.save(dict(state=vars(ctl), cfg=GEN, seed=seed, kind="control"), pc)
    print(f"{p}: {n} courses, {int(st.n_gates.sum())} gates incl. one repeat each; {pc}: {int(ctl.n_gates.sum())} gates")


def load(kind):
    return TrackState(**torch.load(os.path.join(DIR, f"{kind}.pt"), weights_only=False)["state"])


def run(ckpt, kind, seed, device):
    from dronerl.policies import load_policy
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    numbers = False
    if ck.get("kind") == "student" and ck["hp"].get("arch") in ("mem", "count"):     # camera students: as in s2f_compare
        from dronerl.student import GateLights, student_policy
        pol, numbers = student_policy(ckpt, device, window=True, near=(10, 4), leds=GateLights()), True
    else:
        pol = load_policy(ckpt, device)
    st = load(kind)
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    if kind == "loops":
        got = tr["gates"].long()
        j = loop_legs(st).float().argmax(1)                  # loop leg: gate j is the second visit of gate j - 1
        reached = got >= j
        looped = got >= j + 1
        out["loop_reached"] = int(reached.sum())
        out["loop_rate"] = round(float(looped.sum() / reached.sum().clamp(min=1)), 4)
        on_loop = reached & ~looped & ~ok
        rs = tr["reason"][on_loop]
        out["loop_fail_reasons"] = {Reason(int(k)).name: int(v) for k, v in zip(*torch.unique(rs, return_counts=True))}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testsets", action="store_true")
    p.add_argument("--sets", nargs="*", default=["loops", "control"])
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testsets:
        make_testsets()
    for ck in a.checkpoints:
        for kind in a.sets:
            for s in a.seeds:
                t = time.time()
                row = dict(checkpoint=ck, set=kind, seed=s, machine=platform.node(), device=a.device, **run(ck, kind, s, a.device))
                row["seconds"] = round(time.time() - t)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
