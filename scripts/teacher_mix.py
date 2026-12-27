"""Evaluate teachers on a student run's exact training mix (to choose the distillation teacher).
python scripts/teacher_mix.py CKPT [CKPT ...] --out results/s2f_teacher_choice.json [--episodes 2000] [--seeds 11 12] [--replan 10]
Mix (s2f): generator 2 with old_share 0.5, 5 cylinder / 2 box slots per leg, gap_share 0.15, no moving obstacles, difficulty 1,
physics latency walk 4 ms + jitter 2 ms, thrust-to-weight 4-8 (as the student's --phys)."""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.physics import params_from
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

MIX = dict(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15)
PHYS = ["latency_walk=0.004", "latency_jitter=0.002", "tw_range=4,8"]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12])
    p.add_argument("--replan", type=int, default=10)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    keep = ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "gate_pass_rate", "s_per_gate", "gates_avg", "fail_reasons")
    for ck in a.checkpoints:
        pol = load_policy(ck, a.device)
        if getattr(pol, "env_overrides", None):
            pol.env_overrides["route_replan"] = a.replan
        row = dict(machine=platform.node(), replan=a.replan, mix=MIX, phys=PHYS)
        for s in a.seeds:
            t = time.time()
            r = evaluate(pol, a.episodes, 1.0, a.device, seed=s, course_cfg=TrackCfg(**MIX), params=params_from(PHYS))
            row[f"s{s}"] = {k: r[k] for k in keep} | dict(seconds=round(time.time() - t))
            print(ck, s, json.dumps(row[f"s{s}"]), flush=True)
        res[ck] = row
        json.dump(res, open(a.out, "w"), indent=1)
