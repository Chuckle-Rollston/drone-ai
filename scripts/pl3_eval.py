"""Three-gate power loops (owner's definition; TrackCfg.pl3_share, coursegen.add_pl3): fixed test set and evaluation.

    python scripts/pl3_eval.py --make-testsets                  # results/pl3/{pl3,control}.pt (never overwritten)
    python scripts/pl3_eval.py CKPT [CKPT ...] --seeds 11 12 --device mps [--out results/pl3/eval.jsonl]
    python scripts/pl3_eval.py --make-family                    # results/pl3/family.pt (never overwritten)
    python scripts/pl3_eval.py CKPT --sets family --seeds 11 12 [--numbers]

Family test set (the "time to learn the power loop" experiment): 512 courses of TrackCfg(**PRESETS["pl3_family"]) (5-6 gates, one
element each, normal obstacle density), full difficulty, CPU, seed 2029. --numbers draws numbered gates for camera policies
(appearance only).

Test set: 512 generator-2 courses (dense 5+2 slots per leg, full difficulty, route margins 0.7 / 0.35 m, no original-sampler share),
CPU, seed 2028, each with one element; left- and right-handed at random, spacings x -> x+1 upwards and x -> x+2 sideways each
touching (1.92 m = outer frame width, frames exactly adjacent) with chance 0.3, else uniform in 1.92-5 m. Control: the same courses with x+1 and x+2 taken out
again (x keeps the height the element gave it).

Reported per (checkpoint, set, seed): success, crash, miss, lap, s per gate, failure reasons; on the element set also
reached = flights that passed gate x, element = of those, flights that passed x+2, its rate by side (left / right), by vertical and
sideways spacing (touching / 1.92-3 m / 3-5 m), how far they got (x+1 passed), and the failure reasons inside the element.
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import PRESETS, Track, TrackCfg, TrackState, per_leg, pl3_legs

DIR = "results/pl3"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, pl3_share=1.0)


def element(st):
    """(has (N,), x (N,) column of gate x, h (N,) upwards spacing, a (N,) signed sideways spacing, + = left)."""
    el = pl3_legs(st)
    has = el.any(1)
    k = (el.float().argmax(1) - 1).clamp(min=0)
    g = lambda j: st.gate_pos.gather(1, (k + j)[:, None, None].expand(-1, 1, 3))[:, 0]
    y = st.gate_yaw.gather(1, k[:, None])[:, 0]
    d = g(2) - g(0)
    a = -d[:, 0] * y.sin() + d[:, 1] * y.cos()
    return has, k, g(1)[:, 2] - g(0)[:, 2], a


def remove(st):
    N, G = st.gate_yaw.shape
    C, B = per_leg(st)
    has, k, _, _ = element(st)
    col = torch.arange(G)[None].expand(N, -1)
    src = torch.where(has[:, None] & (col > k[:, None]), (col + 2).clamp(max=G - 1), col)
    gone = has[:, None] & (col >= G - 2)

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
    out["n_gates"] = st.n_gates - 2 * has.long()
    out["gate_last"] = (torch.arange(G)[None] == out["n_gates"][:, None] - 1).float()
    out["gate_pos"] = torch.where((torch.arange(G)[None] >= out["n_gates"][:, None])[..., None], torch.tensor([0.0, 0.0, -500.0]), out["gate_pos"])
    return TrackState(**out)


def make_testsets(n=512, seed=2028):
    os.makedirs(DIR, exist_ok=True)
    p, pc = os.path.join(DIR, "pl3.pt"), os.path.join(DIR, "control.pt")
    assert not os.path.exists(p) and not os.path.exists(pc), "test sets exist"
    t = Track(n + 384, "cpu", TrackCfg(**GEN), seed=seed)
    t.reset(torch.ones(n + 384, dtype=torch.bool), torch.ones(n + 384))
    st = t.state
    keep = torch.nonzero(pl3_legs(st).any(1))[:, 0][:n]
    assert len(keep) == n, f"only {len(keep)} courses with an element"
    st = TrackState(**{k: v[keep].clone() for k, v in vars(st).items()})
    torch.save(dict(state=vars(st), cfg=GEN, seed=seed, kind="pl3"), p)
    ctl = remove(st)
    assert not bool(pl3_legs(ctl).any())
    torch.save(dict(state=vars(ctl), cfg=GEN, seed=seed, kind="control"), pc)
    has, k, h, a = element(st)
    T = 1.92 + 1e-3
    print(f"{p}: {n} courses; left {int((a > 0).sum())}, right {int((a < 0).sum())}; touching up {int((h < T).sum())}, sideways "
          f"{int((a.abs() < T).sum())}, both {int(((h < T) & (a.abs() < T)).sum())}; {pc}")


def make_family(n=512, seed=2029):
    p = os.path.join(DIR, "family.pt")
    assert not os.path.exists(p), "test set exists"
    cfg = PRESETS["pl3_family"]
    t = Track(n, "cpu", TrackCfg(**cfg), seed=seed)
    t.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    st = t.state
    assert bool(pl3_legs(st).any(1).all()), "a course without an element"
    torch.save(dict(state=vars(st), cfg=cfg, seed=seed, kind="family"), p)
    has, k, h, a = element(st)
    T = 1.92 + 1e-3
    print(f"{p}: {n} courses, gates {st.n_gates.tolist().count(5)} x 5 / {st.n_gates.tolist().count(6)} x 6; left {int((a > 0).sum())}, "
          f"right {int((a < 0).sum())}; touching up {int((h < T).sum())}, sideways {int((a.abs() < T).sum())}, both {int(((h < T) & (a.abs() < T)).sum())}")


def load(kind):
    return TrackState(**torch.load(os.path.join(DIR, f"{kind}.pt"), weights_only=False)["state"])


def bins(x):
    T = 1.92 + 1e-3
    return {"touching": x < T, "1.92-3": (x >= T) & (x < 3.0), "3-5": x >= 3.0}


def run(ckpt, kind, seed, device, numbers=False):
    from dronerl.policies import load_policy
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("kind") == "student" and ck["hp"].get("arch") in ("mem", "count"):     # camera students: as in s2f_compare
        from dronerl.student import GateLights, student_policy
        pol, numbers = student_policy(ckpt, device, window=True, near=(10, 4), leds=GateLights()), True
    else:
        pol = load_policy(ckpt, device)
    st = load(kind)
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    if kind in ("pl3", "family"):
        got = tr["gates"].long()
        has, k, h, a = element(st)
        reached = got >= k + 1
        top = got >= k + 2
        done = got >= k + 3
        rate = lambda m: [int((reached & m).sum()), round(float((done & reached & m).sum() / (reached & m).sum().clamp(min=1)), 4)]
        out["element_reached"] = int(reached.sum())
        out["element_rate"] = rate(torch.ones_like(reached))[1]
        out["top_rate"] = round(float((top & reached).sum() / reached.sum().clamp(min=1)), 4)
        out["by_side"] = {"left": rate(a > 0), "right": rate(a < 0)}
        out["by_up"] = {b: rate(m) for b, m in bins(h).items()}
        out["by_side_spacing"] = {b: rate(m) for b, m in bins(a.abs()).items()}
        inside = reached & ~done & ~ok
        rs = tr["reason"][inside]
        out["element_fail_reasons"] = {Reason(int(x)).name: int(v) for x, v in zip(*torch.unique(rs, return_counts=True))}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testsets", action="store_true")
    p.add_argument("--make-family", action="store_true")
    p.add_argument("--numbers", action="store_true", help="numbered gates (appearance only; for camera policies)")
    p.add_argument("--sets", nargs="*", default=["pl3", "control"])
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testsets:
        make_testsets()
    if a.make_family:
        make_family()
    for ck in a.checkpoints:
        for kind in a.sets:
            for s in a.seeds:
                t = time.time()
                row = dict(checkpoint=ck, set=kind, seed=s, machine=platform.node(), device=a.device, **run(ck, kind, s, a.device, a.numbers))
                row["seconds"] = round(time.time() - t)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
