"""Split-S (TrackCfg.split_share, coursegen.add_split): fixed test set and evaluation.

    python scripts/split_eval.py --make-testset                 # results/split/split.pt (never overwritten)
    python scripts/split_eval.py CKPT [CKPT ...] --seeds 11 12 --device mps [--out results/split/eval.jsonl]

Test set: 512 generator-1 courses (dense 5+2 obstacle slots per leg, full difficulty, route margins 0.7 / 0.35 m, as the pl3 set),
CPU, seed 2030, each with one split-S: spacing U -> L touching (1.92 m) with chance 0.3, else uniform in 1.92-4.5 m; L up to 0.5 m
to the side; the exit 25-65 degrees left or right of straight back (or L is the finish).

Reported per (checkpoint, seed): success, crash, miss, lap, s per gate, failure reasons; reached = flights that passed U,
element = of those, flights that also passed L; its rate by spacing (touching / 1.92-3 / 3-4.5 m), by exit side (left / right /
L is the finish) and the failure reasons between U and L.
"""
import argparse, json, math, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg, TrackState, split_legs

DIR = "results/split"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, split_share=1.0)


def element(st):
    """(has (N,), u (N,) column of U, h (N,) spacing, exit (N,): +1 left, -1 right, 0 L is the finish)."""
    e = split_legs(st)
    has = e.any(1)
    L = e.float().argmax(1)
    U = (L - 1).clamp(min=0)
    g = lambda x, i: x.gather(1, i.view(-1, 1, *[1] * (x.dim() - 2)).expand(-1, 1, *x.shape[2:]))[:, 0]
    pu, pl = g(st.gate_pos, U), g(st.gate_pos, L)
    h = pu[:, 2] - pl[:, 2]
    nx = g(st.gate_pos, (L + 1).clamp(max=st.gate_pos.shape[1] - 1))
    back = g(st.gate_yaw, U) + math.pi
    v = nx[:, :2] - pu[:, :2]
    off = torch.remainder(torch.atan2(v[:, 1], v[:, 0]) - back + math.pi, 2 * math.pi) - math.pi
    ex = torch.where(L + 1 >= st.n_gates, 0.0, torch.sign(off))
    return has, U, h, ex


def make_testset(n=512, seed=2030):
    os.makedirs(DIR, exist_ok=True)
    p = os.path.join(DIR, "split.pt")
    assert not os.path.exists(p), "test set exists"
    m = n + 256
    t = Track(m, "cpu", TrackCfg(**GEN), seed=seed)
    t.reset(torch.ones(m, dtype=torch.bool), torch.ones(m))
    st = t.state
    keep = torch.nonzero(split_legs(st).any(1))[:, 0][:n]
    assert len(keep) == n, f"only {len(keep)} courses with an element"
    st = TrackState(**{k: v[keep].clone() for k, v in vars(st).items()})
    torch.save(dict(state=vars(st), cfg=GEN, seed=seed, kind="split"), p)
    has, U, h, ex = element(st)
    T = 1.92 + 1e-3
    print(f"{p}: {n} courses, gates {st.n_gates.min().item()}-{st.n_gates.max().item()}; touching {int((h < T).sum())}, 1.92-3 m "
          f"{int(((h >= T) & (h < 3)).sum())}, 3-4.5 m {int((h >= 3).sum())}; exit left {int((ex > 0).sum())}, right {int((ex < 0).sum())}, "
          f"finish {int((ex == 0).sum())}")


def load():
    return TrackState(**torch.load(os.path.join(DIR, "split.pt"), weights_only=False)["state"])


def run(ckpt, seed, device, numbers=False):
    from dronerl.policies import load_policy
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("kind") == "student" and ck["hp"].get("arch") in ("mem", "count"):     # camera students: as in s2f_compare
        from dronerl.student import GateLights, student_policy
        pol, numbers = student_policy(ckpt, device, window=True, near=(10, 4), leds=GateLights()), True
    else:
        pol = load_policy(ckpt, device)
    st = load()
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    got = tr["gates"].cpu().long()
    has, U, h, ex = element(st)
    reached = got >= U + 1
    done = got >= U + 2
    T = 1.92 + 1e-3
    rate = lambda m: [int((reached & m).sum()), round(float((done & reached & m).sum() / (reached & m).sum().clamp(min=1)), 4)]
    out["element_reached"] = int(reached.sum())
    out["element_rate"] = rate(torch.ones_like(reached))[1]
    out["by_spacing"] = {"touching": rate(h < T), "1.92-3": rate((h >= T) & (h < 3)), "3-4.5": rate(h >= 3)}
    out["by_exit"] = {"left": rate(ex > 0), "right": rate(ex < 0), "finish": rate(ex == 0)}
    inside = reached & ~done & ~ok.cpu()
    rs = tr["reason"].cpu()[inside]
    out["element_fail_reasons"] = {Reason(int(x)).name: int(v) for x, v in zip(*torch.unique(rs, return_counts=True))}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testset", action="store_true")
    p.add_argument("--seeds", type=int, nargs="*", default=[11])
    p.add_argument("--numbers", action="store_true", help="numbered gates (appearance only; for camera policies)")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(DIR, "eval.jsonl"))
    a = p.parse_args()
    if a.make_testset:
        make_testset()
    for ck in a.checkpoints:
        for s in a.seeds:
            t = time.time()
            row = dict(checkpoint=ck, set="split", seed=s, machine=platform.node(), device=a.device, **run(ck, s, a.device, a.numbers))
            row["seconds"] = round(time.time() - t)
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
