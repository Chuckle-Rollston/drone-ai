"""Fly a policy from recorded demo-start states (the states DemoStarts would reset into, gap-weighted) and report how often it
goes through a gap, and how the flight ends. Usage: demo_start_eval.py CKPT FLIGHT_DIR [episodes] [seed] [gap|decision]
gap: states up to 1.5 s before a gap (as in training, gap_weight 4); decision: only the decision window, 8 m before the gate that
precedes a pair to 0.3 s after it (does the policy carry on through the following pair?)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.demostarts import DemoStarts, gap_crossings
from dronerl.env import EnvCfg, RaceEnv
from dronerl.flights import load_flights
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

ck, folder = sys.argv[1], sys.argv[2]
E = int(sys.argv[3]) if len(sys.argv) > 3 else 512
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 11
mode = sys.argv[5] if len(sys.argv) > 5 else "gap"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
_, flights = load_flights(folder)
pol = load_policy(ck, dev)
ov = dict(getattr(pol, "env_overrides", None) or {})
tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
ecfg = EnvCfg(**ov)
env = RaceEnv(E, dev, ecfg, TrackCfg(pad_gates=max(f.n_gates for f in flights), **tk), seed=seed, auto_reset=False)
env.fixed_difficulty = 1.0
kw = dict(gap_weight=0.0, decision_weight=1.0, base=0.0) if mode == "decision" else {}
env.demo = DemoStarts(flights, env.device, env.course.cols, env.sim.get_state().shape[1], **kw)
env.demo_prob = 1.0
env.reset_mask(torch.ones(E, dtype=torch.bool, device=dev))
if hasattr(pol, "reset"):
    pol.reset(env)
obs, _ = env.observe()
# the recorded course of each env, as demostarts sees it (all flights share a course here; take each env's flight)
flight_of = []
for i in range(E):
    p = env.sim.pos[i].cpu().numpy()
    k = int(np.argmin([np.abs(f.pos - p).sum(1).min() for f in flights]))
    flight_of.append(k)
pos, live = [env.sim.pos.cpu().numpy()], np.ones(E, bool)
outcome = np.zeros(E, int)        # 0 still flying, 1 success, 2 crash/miss, 3 timeout
for t in range(1500):
    obs, _, _, done, timeout, info = env.step(pol(env, obs))
    d = done.cpu().numpy() & live
    outcome[d & info["success"].cpu().numpy()] = 1
    outcome[d & (info["crashed"] | info["missed"]).cpu().numpy()] = 2
    outcome[d & timeout.cpu().numpy() & (outcome == 0)] = 3
    live &= ~d
    pos.append(np.where(live[:, None], env.sim.pos.cpu().numpy(), pos[-1]))
    if not live.any():
        break
P = np.stack(pos, 1)
thr = []
for i in range(E):
    c = flights[flight_of[i]].course
    g = gap_crossings(P[i][:251 if mode == "decision" else 76], c)   # the next gap: within 0.75 s (gap mode) or 2.5 s (decision mode)
    thr.append(g.any())
thr = np.array(thr)
print(dict(episodes=E, mode=mode, through_next=float(thr.mean()), success=float((outcome == 1).mean()), crash=float((outcome == 2).mean()),
           through_any=float(np.mean([gap_crossings(P[i], flights[flight_of[i]].course).any() for i in range(E)]))))
