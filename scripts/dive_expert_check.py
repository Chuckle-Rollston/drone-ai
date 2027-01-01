import sys, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import elem_eval
from dronerl.env import EnvCfg, RaceEnv
from dronerl.track import TrackCfg, hgates
from dronerl.pilot import DiveExpert
from dronerl.policies import load_policy
dev = sys.argv[1]; n = int(sys.argv[2]); mode = sys.argv[3]
st = elem_eval.load("hgdive"); st = type(st)(**{k: v[:n] for k, v in vars(st).items()})
import dataclasses
ck = torch.load("runs/hgd1c/ckpt_00500.pt", map_location="cpu", weights_only=False)
fl = {f.name for f in dataclasses.fields(EnvCfg)}
ecfg = EnvCfg(**{k: v for k, v in ck["env_cfg"].items() if k in fl})
ecfg = dataclasses.replace(ecfg, hg_start=float(sys.argv[4]), hg_start_dive=1.0, mid_start=0.0, loop_start=0.0, dive_start=0.0, push_prob=0.0)
env = RaceEnv(n, dev, ecfg, TrackCfg(layout=st), seed=11, auto_reset=True)
env.fixed_difficulty = 0.5
env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
k0 = env.next_gate.clone()
isdive = (hgates(env.course.state) & (env.course.state.gate_pitch < 0)).gather(1, k0[:, None])[:, 0]
ex = DiveExpert()
pol = load_policy("runs/hgd1c/ckpt_00500.pt", dev) if mode != "expert" else None
obs, _ = env.observe()
best = env.next_gate.clone()
live = torch.ones(n, dtype=torch.bool, device=env.device); wsum = torch.zeros(n, device=env.device); steps = torch.zeros(n, device=env.device)
for t in range(int(sys.argv[5])):
    ea, w = ex(env, obs)
    if mode == "expert": a = torch.where(w[:, None], ea, ea)
    elif mode == "policy": a = pol(env, obs)
    elif mode == "handover": a = torch.where(w[:, None], ea, pol(env, obs))
    else: a = torch.where((w & (torch.rand(n, device=env.device) < 0.5))[:, None], ea, pol(env, obs))
    ng = env.next_gate.clone()
    obs, _, _, done, _, info = env.step(a)
    best = torch.where(live & done & ~(info['crashed'] | info['missed']), torch.maximum(best, ng + 1), best)
    wsum += (w & live).float(); steps += live.float()
    best = torch.where(live, torch.maximum(best, env.next_gate), best) if t else best
    live &= ~done
    if not live.any(): break
passed = (env.next_gate > k0) | ((~live) & info["success"])

from dronerl.track import hgates as _h
dv = (_h(env.course.state) & (env.course.state.gate_pitch < 0))
G = dv.shape[1]; kk = torch.arange(G, device=env.device)[None]
reached = dv & (kk >= k0[:, None]) & (kk <= best[:, None]); passed_g = dv & (kk >= k0[:, None]) & (kk < best[:, None])
print("dive gates reached", int(reached.sum()), "passed", int(passed_g.sum()), round(float(passed_g.sum() / reached.sum().clamp(min=1)), 3))
print(mode, "dive envs", int(isdive.sum()), "dive passed", round(float((best > k0)[isdive].float().mean()), 3), "label share", round(float(wsum.sum() / steps.sum()), 3))
