"""Reward magnitudes of the speed terms (EnvCfg.r_gate_fast, k_fast) on rollouts of a checkpoint, before launching fs1* runs.

    python scripts/fast_reward_check.py CKPT --episodes 1024 --seed 11 [--set k=v ...] [--track k=v ...]

Flies the checkpoint (deterministic) once per env on the training mix and reports, per episode, the return of the base reward
and what each speed term adds (sums until each episode ends), plus success, lap, s per gate.
"""
import argparse, dataclasses, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.physics import params_from
from dronerl.policies import load_policy
from dronerl.track import TrackCfg


def parse(obj, kvs):
    for kv in kvs:
        assert "=" in kv, kv
        k, v = kv.split("=", 1)
        if not hasattr(obj, k):     # e.g. PPOCfg fields of a train.py --set line
            continue
        old = getattr(obj, k)
        setattr(obj, k, tuple(float(x) for x in v.split(",")) if isinstance(old, tuple) else type(old)(float(v)))
    return obj


p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--episodes", type=int, default=1024)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--set", nargs="*", default=[])
p.add_argument("--track", nargs="*", default=[])
p.add_argument("--phys", nargs="*", default=[])
a = p.parse_args()
pol = load_policy(a.ckpt, a.device)
base = parse(EnvCfg(), a.set)
ov = dict(getattr(pol, "env_overrides", {}) or {})
tcfg = parse(TrackCfg(), a.track)
tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
tcfg = dataclasses.replace(tcfg, **tk)
base = dataclasses.replace(base, **ov)
off = dataclasses.replace(base, r_gate_fast=0.0, k_fast=0.0)
cfgA = dataclasses.replace(off, r_gate_fast=base.r_gate_fast or 20.0)
cfgB = dataclasses.replace(off, k_fast=base.k_fast or 1.0)
envs = [RaceEnv(a.episodes, a.device, c, tcfg, params_from(a.phys), seed=a.seed, auto_reset=False) for c in (off, cfgA, cfgB)]
for e in envs:
    e.fixed_difficulty = 1.0
    e.reset_mask(torch.ones(a.episodes, dtype=torch.bool, device=e.device))
env = envs[0]
obs, _ = env.observe()
if hasattr(pol, "reset"):
    pol.reset(env)
live = torch.ones(a.episodes, dtype=torch.bool, device=env.device)
R = torch.zeros(3, a.episodes, device=env.device)
ok = torch.zeros_like(live)
lap = torch.zeros(a.episodes, device=env.device)
for t in range(int(env.goal.max()) * env.cfg.steps_per_gate + 500):
    act = pol(env, obs)
    outs = [e.step(act) for e in envs]          # same seeds, same actions: identical flights, only the reward differs
    obs = outs[0][0]
    for i, o in enumerate(outs):
        R[i] += o[2] * live
    info, done = outs[0][5], outs[0][3]
    end = done & live
    ok |= info["success"] & end
    lap = torch.where(end, info["lap"], lap)
    live = live & ~done
    if t % 25 == 24 and not live.any():
        break
assert torch.allclose(envs[1].sim.pos, envs[0].sim.pos) and torch.allclose(envs[2].sim.pos, envs[0].sim.pos)
spg = (lap[ok] / env.goal[ok]).mean()
out = dict(success=ok.float().mean().item(), s_per_gate=spg.item(), base_return=R[0].mean().item(),
           gate_fast_adds=(R[1] - R[0]).mean().item(), gate_fast_r=cfgA.r_gate_fast, gate_tau=cfgA.gate_tau,
           k_fast_adds=(R[2] - R[0]).mean().item(), k_fast=cfgB.k_fast, fast_vref=cfgB.fast_vref,
           per_gate_fast_success=((R[1] - R[0])[ok] / env.goal[ok]).mean().item(), per_gate_kfast_success=((R[2] - R[0])[ok] / env.goal[ok]).mean().item(),
           base_per_gate_success=(R[0][ok] / env.goal[ok]).mean().item())
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}))
