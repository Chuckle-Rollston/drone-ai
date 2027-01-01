"""Dive (TrackCfg.dive_share, coursegen.add_dive): fixed test set and evaluation.

    python scripts/dive_eval.py --make-testset                 # results/dive/dive.pt (never overwritten)
    python scripts/dive_eval.py CKPT [CKPT ...] --seeds 11 12 --device mps [--out results/dive/eval.jsonl]

Test set: 512 generator-1 courses (dense 5+2 obstacle slots per leg, full difficulty, route margins 0.7 / 0.35 m, as the pl3 and
split sets), CPU, seed 2031, each with one dive: gate 1 upright, gates 2-4 flat and stacked dive_vert apart (the tightest 0.6 m with
chance 0.3, else uniform in 0.6-2.0 m), gate 5 upright under gate 4's far edge, in line with gate 1; gate 5 may be the finish.

Reported per (checkpoint, seed): success, crash, miss, lap, s per gate, failure reasons; reached = flights that passed every gate
before the dive's gate 1; element = of those, flights that also passed gate 5; the same given gate 1 passed; per-gate pass rates
inside the element (gate j passed / gate j reached, j = 1..5); the element rate by spacing (0.6 / 0.6-1.3 / 1.3-2.0 m) and with gate
5 the finish or not; the failure reasons inside the element (after reaching gate 1, before passing gate 5), by the gate being flown to.
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg, TrackState, dive_legs

DIR = "results/dive"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, dive_share=1.0)


def element(st):
    """(has (N,), k (N,) column of gate 1, h (N,) spacing of the flat gates, last (N,) gate 5 is the finish)."""
    d = dive_legs(st)
    has = d.any(1)
    k = (d.float().argmax(1) - 1).clamp(min=0)
    g = lambda x, i: x.gather(1, i.view(-1, 1, *[1] * (x.dim() - 2)).expand(-1, 1, *x.shape[2:]))[:, 0]
    h = g(st.gate_pos, k + 1)[:, 2] - g(st.gate_pos, k + 2)[:, 2]
    return has, k, h, k + 5 >= st.n_gates


def make_testset(n=512, seed=2031):
    os.makedirs(DIR, exist_ok=True)
    p = os.path.join(DIR, "dive.pt")
    assert not os.path.exists(p), "test set exists"
    m = n + 512
    t = Track(m, "cpu", TrackCfg(**GEN), seed=seed)
    t.reset(torch.ones(m, dtype=torch.bool), torch.ones(m))
    st = t.state
    keep = torch.nonzero(dive_legs(st).any(1))[:, 0][:n]
    assert len(keep) == n, f"only {len(keep)} courses with an element"
    st = TrackState(**{k: v[keep].clone() for k, v in vars(st).items()})
    torch.save(dict(state=vars(st), cfg=GEN, seed=seed, kind="dive"), p)
    has, k, h, last = element(st)
    print(f"{p}: {n} courses, gates {st.n_gates.min().item()}-{st.n_gates.max().item()}; spacing 0.6 m {int((h < 0.601).sum())}, "
          f"0.6-1.3 m {int(((h >= 0.601) & (h < 1.3)).sum())}, 1.3-2.0 m {int((h >= 1.3).sum())}; gate 5 the finish {int(last.sum())}; "
          f"gate 1 = gate {k.min().item() + 1}-{k.max().item() + 1}")


def load():
    return TrackState(**torch.load(os.path.join(DIR, "dive.pt"), weights_only=False)["state"])


def run(ckpt, seed, device, numbers=False):
    from dronerl.policies import load_policy
    pol = load_policy(ckpt, device)
    st = load()
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    out = {k: r[k] for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    got = tr["gates"].cpu().long()
    has, k, h, last = element(st)
    reached = got >= k                                  # every gate before gate 1 passed
    done = got >= k + 5
    rate = lambda base, m: [int((base & m).sum()), round(float((done & base & m).sum() / (base & m).sum().clamp(min=1)), 4)]
    one = torch.ones_like(reached)
    out["element_reached"] = int(reached.sum())
    out["element_rate"] = rate(reached, one)[1]
    out["element_rate_given_gate1"] = rate(got >= k + 1, one)[1]
    out["gate_rates"] = {f"gate{j + 1}": [int((got >= k + j).sum()), round(float((got >= k + j + 1).sum() / (got >= k + j).sum().clamp(min=1)), 4)]
                         for j in range(5)}
    out["by_spacing"] = {"0.6": rate(reached, h < 0.601), "0.6-1.3": rate(reached, (h >= 0.601) & (h < 1.3)), "1.3-2.0": rate(reached, h >= 1.3)}
    out["by_finish"] = {"gate5_finish": rate(reached, last), "course_goes_on": rate(reached, ~last)}
    inside = reached & ~done & ~ok.cpu()
    rs, at = tr["reason"].cpu()[inside], (got - k + 1)[inside]          # at: the element gate being flown to (1..5)
    out["element_fail_reasons"] = {Reason(int(x)).name: int(v) for x, v in zip(*torch.unique(rs, return_counts=True))}
    out["element_fail_at"] = {f"gate{int(g)}": {Reason(int(x)).name: int(((at == g) & (rs == x)).sum()) for x in torch.unique(rs[at == g])}
                              for g in torch.unique(at)}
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
            row = dict(checkpoint=ck, set="dive", seed=s, machine=platform.node(), device=a.device, **run(ck, s, a.device, a.numbers))
            row["seconds"] = round(time.time() - t)
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
