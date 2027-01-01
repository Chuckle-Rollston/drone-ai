"""Rate / thrust saturation of a teacher on a test set (24 Dec 2026, Task 1 of the hard-course plan).

    python scripts/rate_sat.py CKPT [CKPT ...] --set fast --episodes 256 --seed 11 [--out results/fast/rate_sat.jsonl]

For every live step of every flight: the action the policy sent (clipped to [-1, 1]) and the body rates reached. Reports, overall and
on the steps inside a three-gate power loop (next gate x+1 or x+2) and inside a split-S (next gate L):
  * share of steps with |roll|, |pitch|, |yaw| command >= 0.95 (each and any), and with thrust >= 0.95 (at +1);
  * achieved |body rate| / max_rate per axis: mean, 95th and 99th percentile, share above 0.9.
"""
import argparse, json, os, platform, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.physics import QuadParams
from dronerl.track import TrackCfg, TrackState, pl3_legs, split_legs

SETS = {"fast": "results/fast/fast.pt", "split": "results/split/split.pt", "pl3": "results/pl3/pl3.pt", "hard": "results/hard/hard.pt"}


def stats(act, om, m, max_rate):
    a = act[m]
    w = om[m].abs() / max_rate
    if a.shape[0] == 0:
        return dict(steps=0)
    sat = a[:, 1:].abs() >= 0.95
    q = lambda x, p: round(float(torch.quantile(x, p)), 3)
    return dict(steps=int(a.shape[0]),
                cmd_sat=dict(roll=round(float(sat[:, 0].float().mean()), 4), pitch=round(float(sat[:, 1].float().mean()), 4),
                             yaw=round(float(sat[:, 2].float().mean()), 4), any=round(float(sat.any(1).float().mean()), 4)),
                thrust_max=round(float((a[:, 0] >= 0.95).float().mean()), 4), thrust_min=round(float((a[:, 0] <= -0.95).float().mean()), 4),
                thrust_mean=round(float(a[:, 0].mean()), 3),
                rate_frac={ax: dict(mean=round(float(w[:, i].mean()), 3), p95=q(w[:, i], 0.95), p99=q(w[:, i], 0.99),
                                    above90=round(float((w[:, i] > 0.9).float().mean()), 4)) for i, ax in enumerate(("roll", "pitch", "yaw"))})


def run(ckpt, kind, n, seed, device):
    from dronerl.policies import load_policy
    pol = load_policy(ckpt, device)
    d = torch.load(SETS[kind], weights_only=False)["state"]
    st = TrackState(**{k: v[:n].clone() for k, v in d.items()})
    params = getattr(pol, "params", None)
    r, tr, env, ok, lap = evaluate(pol, n, 1.0, device, seed, course_cfg=TrackCfg(layout=st), record=True, params=params)
    max_rate = torch.tensor(env.sim.params.max_rate)
    live = tr["live"]                                      # (T,N)
    # tr["action"] is env.hist[:, 0] logged before each step = the previous command; shift by one so step t has the command sent at t
    act = torch.cat((tr["action"][1:], tr["action"][-1:]), 0).clamp(-1, 1)
    om = tr["omega"]
    ng = tr["gates_passed"].long()                         # next gate index before each step
    sp = split_legs(st)
    el = pl3_legs(st) & ~sp
    G = el.shape[1]
    leg = lambda L: L.gather(1, ng.clamp(max=G - 1).T).T  # (T,N): the leg being flown is an element leg
    in_pl3 = leg(el) & live
    in_split = leg(sp) & live
    out = dict(success=r["success_rate"], s_per_gate=r.get("s_per_gate"), max_rate=max_rate.tolist(),
               all=stats(act, om, live, max_rate), pl3=stats(act, om, in_pl3, max_rate), split=stats(act, om, in_split, max_rate),
               elements=stats(act, om, in_pl3 | in_split, max_rate),
               ordinary=stats(act, om, live & ~in_pl3 & ~in_split, max_rate))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--set", default="fast")
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="results/fast/rate_sat.jsonl")
    a = p.parse_args()
    for ck in a.checkpoints:
        row = dict(checkpoint=ck, set=a.set, seed=a.seed, episodes=a.episodes, machine=platform.node(), device=a.device,
                   **run(ck, a.set, a.episodes, a.seed, a.device))
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
