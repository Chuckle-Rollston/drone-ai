"""Horizontal gates from warm-up starts (25 Dec 2026): every hgate2 course starts hg_start_dist (8-15 m) before its first horizontal
gate on the approach line at SPEED m/s (EnvCfg.hg_start = 1). Reports, per checkpoint, the share of first episodes that pass that gate,
by its rise (quarter-turn radius) and the start speed, and the median speed when 1.5 m (plan) from it.

    python scripts/hgate_warm_eval.py CKPT... [--speed 6 10] [--seed 11]
"""
import argparse, dataclasses, json, os, platform, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.coursegen import hgate_geometry
from dronerl.env import EnvCfg, RaceEnv
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, hgates
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--speed", type=float, nargs=2, default=[6.0, 10.0])
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--out", default="results/elements/hgate_warm.jsonl")
a = p.parse_args()
st0 = elem_eval.load("hgate2")
has = hgates(st0).any(1)
for ck in a.ckpts:
    st = elem_eval.load("hgate2")
    pol = load_policy(ck, a.device)
    ov = dict(getattr(pol, "env_overrides", None) or {})
    ov["route_replan"] = 20
    tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
    cfg = dataclasses.replace(EnvCfg(), **ov, dive_shape=True, hg_start=1.0, hg_start_speed=tuple(a.speed))
    n = len(st.n_gates)
    env = RaceEnv(n, a.device, cfg, dataclasses.replace(TrackCfg(layout=st), **tk), getattr(pol, "params", None), seed=a.seed, auto_reset=True)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    obs, _ = env.observe()
    if hasattr(pol, "reset"):
        pol.reset(env)
    k = env.next_gate.clone()
    g = env.course.state.gate_pos[torch.arange(n, device=env.device), k]
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    passed = torch.zeros_like(live)
    v15 = torch.full((n,), float("nan"), device=env.device)
    speed0 = env.sim.vel.norm(dim=1).clone()
    for t in range(400):
        near = live & torch.isnan(v15) & ((env.sim.pos[:, :2] - g[:, :2]).norm(dim=1) < 1.5)
        v15 = torch.where(near, env.sim.vel.norm(dim=1), v15)
        obs, _, _, done, _, info = env.step(pol(env, obs))
        passed |= live & (env.next_gate > k) & ~(done & (info["crashed"] | info["missed"]))
        live = live & ~done & (env.next_gate <= k)
    use = has.to(env.device)
    rise = hgate_geometry(st0)["rise"].to(env.device)[torch.arange(n, device=env.device), k]
    res = dict(checkpoint=ck, seed=a.seed, machine=platform.node(), start_speed=a.speed, courses=int(use.sum()),
               pass_rate=round(float(passed[use].float().mean()), 3),
               by_rise={f"{lo}-{hi}": round(float(passed[use & (rise >= lo) & (rise < hi)].float().mean()), 3) for lo, hi in ((1.5, 1.85), (1.85, 2.2), (2.2, 2.6))},
               by_start_speed={f"{lo}-{hi}": round(float(passed[use & (speed0 >= lo) & (speed0 < hi)].float().mean()), 3) for lo, hi in ((6, 7.5), (7.5, 9), (9, 10.01))},
               speed_1p5m_median=round(float(v15[use & ~torch.isnan(v15)].median()), 2))
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(res) + "\n")
