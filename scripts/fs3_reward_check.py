"""Reward magnitudes for the fs3 arms on rollouts of a checkpoint (deterministic), before launching.

    python scripts/fs3_reward_check.py CKPT --episodes 1024 --seed 11 --set k=v ... --track k=v ... [--json OUT]

The --set values win over the checkpoint's stored env overrides. Copies of the env see the same actions (identical flights);
each copy zeroes one term, so the term's share of the return = full - copy. Terms: r_gate_fast, r_lap_fast, k_near, r_crash,
k_smooth + k_rate, r_gate + r_finish, r_time. Reports mean per episode and per gate, for all episodes and successful ones.
"""
import argparse, dataclasses, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.physics import params_from
from dronerl.policies import load_policy
from dronerl.track import TrackCfg


def conv(old, v):
    if isinstance(old, tuple):
        return tuple(float(x) for x in v.split(","))
    if isinstance(old, bool):
        return bool(int(float(v)))
    return type(old)(float(v))


def parse(obj, kvs):
    out = {}
    for kv in kvs:
        k, v = kv.split("=", 1)
        if hasattr(obj, k):
            out[k] = conv(getattr(obj, k), v)
    return dataclasses.replace(obj, **out), out


p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--episodes", type=int, default=1024)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--set", nargs="*", default=[])
p.add_argument("--track", nargs="*", default=[])
p.add_argument("--phys", nargs="*", default=[])
p.add_argument("--json", default=None)
p.add_argument("--tag", default="")
a = p.parse_args()
pol = load_policy(a.ckpt, a.device)
ov = dict(getattr(pol, "env_overrides", {}) or {})
tcfg, _ = parse(TrackCfg(), a.track)
tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
tcfg = dataclasses.replace(tcfg, **tk)
full = dataclasses.replace(EnvCfg(), **{k: v for k, v in ov.items() if hasattr(EnvCfg(), k)})
full, given = parse(full, a.set)
terms = dict(gate_fast=dict(r_gate_fast=0.0), lap_fast=dict(r_lap_fast=0.0), near=dict(k_near=0.0), crash=dict(r_crash=0.0),
             smooth_rate=dict(k_smooth=0.0, k_rate=0.0), gate_finish=dict(r_gate=0.0, r_finish=0.0), time=dict(r_time=0.0))
cfgs = [full] + [dataclasses.replace(full, **z) for z in terms.values()]
envs = [RaceEnv(a.episodes, a.device, c, tcfg, params_from(a.phys), seed=a.seed, auto_reset=False) for c in cfgs]
for e in envs:
    e.fixed_difficulty = 1.0
    e.reset_mask(torch.ones(a.episodes, dtype=torch.bool, device=e.device))
env = envs[0]
obs, _ = env.observe()
if hasattr(pol, "reset"):
    pol.reset(env)
live = torch.ones(a.episodes, dtype=torch.bool, device=env.device)
R = torch.zeros(len(envs), a.episodes, device=env.device)
ok = torch.zeros_like(live)
lap = torch.zeros(a.episodes, device=env.device)
for t in range(int(env.goal.max()) * env.cfg.steps_per_gate + 500):
    act = pol(env, obs)
    outs = [e.step(act) for e in envs]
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
for e in envs[1:]:
    assert torch.allclose(e.sim.pos, env.sim.pos)
g = env.goal.float()
res = dict(tag=a.tag, ckpt=a.ckpt, set=a.set, success=ok.float().mean().item(), s_per_gate=(lap[ok] / g[ok]).mean().item(),
           ret=R[0].mean().item(), ret_success=R[0][ok].mean().item(), ret_fail=R[0][~ok].mean().item() if (~ok).any() else 0.0,
           ret_per_gate_success=(R[0][ok] / g[ok]).mean().item())
for i, name in enumerate(terms, 1):
    d = R[0] - R[i]
    res[name] = d.mean().item()
    res[name + "_per_gate_succ"] = (d[ok] / g[ok]).mean().item()
    res[name + "_fail"] = d[~ok].mean().item() if (~ok).any() else 0.0
res["progress_rest"] = R[0].mean().item() - sum(res[n] for n in terms)
res = {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}
print(json.dumps(res))
if a.json:
    with open(a.json, "a") as f:
        f.write(json.dumps(res) + "\n")
