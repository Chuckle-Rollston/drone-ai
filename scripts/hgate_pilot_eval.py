"""Scripted horizontal-gate pilot (dronerl.pilot.HGatePilot) on the hgate2 set (25 Dec 2026): every course starts from a warm-up start
(EnvCfg.hg_start = 1: 8-15 m before its first horizontal gate on the approach line, 6-10 m/s) and the pilot flies that gate, its exit and
the gate after it (segment mode). Reports pass rates of the horizontal gate (climbing / diving) and of the next gate, the peak thrust
(in g, against the battery's maximum) and the share of steps with a saturated rate command, at the given difficulty (0 = nominal
physics, no wind; 1 = full randomisation).

    python scripts/hgate_pilot_eval.py [--difficulty 0 1] [--device cpu] [--n 512] [--v-max 14]
"""
import argparse, dataclasses, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.pilot import HGatePilot
from dronerl.track import TrackCfg, hgates
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--difficulty", type=float, nargs="+", default=[0.0, 1.0])
p.add_argument("--device", default="cpu")
p.add_argument("--n", type=int, default=512)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--v-max", type=float, default=14.0)
p.add_argument("--a-lat", type=float, default=25.0)
p.add_argument("--out", default="results/elements/hgate_pilot.jsonl")
p.add_argument("--set", default="hgate2", help="hgate2 or hgdive (25 Dec: the dive test set)")
a = p.parse_args()


def run(diff):
    st = elem_eval.load(a.set)
    st = type(st)(**{k: v[:a.n] for k, v in vars(st).items()})
    n = len(st.n_gates)
    cfg = EnvCfg(dive_shape=True, hg_start=1.0, k_xt=0.05)
    env = RaceEnv(n, a.device, cfg, TrackCfg(layout=st), seed=a.seed, auto_reset=True)
    env.fixed_difficulty = diff
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    has = hgates(st).any(1).to(env.device)
    k = env.next_gate.clone()
    climb = (st.gate_pitch.to(env.device)[torch.arange(n, device=env.device), k] > 0)
    pilot = HGatePilot(v_max=a.v_max, a_lat=a.a_lat, segment=True)
    t0 = time.time()
    pilot.reset(env)
    t_plan = time.time() - t0
    obs, _ = env.observe()
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    got1, got2 = torch.zeros_like(live), torch.zeros_like(live)
    sat, steps, tsat = torch.zeros(n, device=env.device), torch.zeros(n, device=env.device), torch.zeros(n, device=env.device)
    reason = torch.zeros(n, dtype=torch.long, device=env.device)
    for t in range(pilot.ref[0].shape[1] + 50):
        act = pilot(env, obs)
        sat += ((act[:, 1:].abs() >= 0.999).any(1) & live).float()
        tsat += ((act[:, 0] >= 0.999) & live).float()
        steps += live.float()
        obs, _, _, done, _, info = env.step(act)
        bad = done & (info["crashed"] | info["missed"])
        got1 |= live & (env.next_gate > k) & ~bad
        got2 |= live & (env.next_gate > k + 1) & ~bad
        reason = torch.where(live & bad, info["reason"], reason)
        live = live & ~done & (env.next_gate <= k + 1)
    u = has
    from dronerl.course import Reason
    fails = {Reason(int(r)).name: int(c) for r, c in zip(*torch.unique(reason[u & ~got1].cpu(), return_counts=True))}
    return dict(difficulty=diff, courses=int(u.sum()), hgate_pass=round(float(got1[u].float().mean()), 3),
                climb_pass=round(float(got1[u & climb].float().mean()), 3), dive_pass=round(float(got1[u & ~climb].float().mean()), 3),
                climbs=int((u & climb).sum()), dives=int((u & ~climb).sum()), next_gate_pass=round(float(got2[u].float().mean()), 3),
                peak_thrust_g_median=round(float(pilot.peak[u, 0].median()), 2), peak_thrust_g_max=round(float(pilot.peak[u, 0].max()), 2),
                rate_saturated_share=round(float((sat[u] / steps[u].clamp(min=1)).mean()), 4),
                thrust_saturated_share=round(float((tsat[u] / steps[u].clamp(min=1)).mean()), 4), plan_seconds=round(t_plan, 1),
                hgate_fail_reasons=fails)


for d in a.difficulty:
    res = dict(pilot="HGatePilot", v_max=a.v_max, a_lat=a.a_lat, seed=a.seed, machine=platform.node(), device=a.device, **run(d))
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(res) + "\n")
