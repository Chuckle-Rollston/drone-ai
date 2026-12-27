"""Are sliding-gate passes physically flyable? (26 Dec 2026, coordinator.) Flies every course of a sliding-gate set (mgate_hard by
default) with the scripted oracle dronerl.pilot.MGateOraclePilot, which plans through each sliding gate where it will be when the
plan gets there, and with the same pilot planned through the gates' positions at time 0 (no timing). Whole courses from the start,
nominal physics (difficulty 0) and full randomisation (1). Per gate reached (the drone passed the gate before it): passed or not.
Sliding gates are binned by peak speed (|a| w, m/s) and period (2 pi / w, s); still gates give the pilot's own ceiling.

    python scripts/mgate_feasibility.py [--set mgate_hard] [--difficulty 0 1] [--device mps] [--out results/elements/mgate_feasibility.jsonl]
"""
import argparse, json, math, os, platform, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.pilot import MGateOraclePilot
from dronerl.track import TrackCfg
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--set", default="mgate_hard")
p.add_argument("--difficulty", type=float, nargs="+", default=[0.0, 1.0])
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--n", type=int, default=512)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--v-max", type=float, default=12.0)
p.add_argument("--out", default="results/elements/mgate_feasibility.jsonl")
a = p.parse_args()
SPEED = [0.0, 2.0, 4.0, 6.0, 99.0]
PERIOD = [0.0, 2.5, 3.5, 99.0]


def fly(st, diff, oracle):
    n = len(st.n_gates)
    env = RaceEnv(n, a.device, EnvCfg(k_xt=0.05), TrackCfg(layout=st), seed=a.seed, auto_reset=True)
    env.fixed_difficulty = diff
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    pilot = MGateOraclePilot(oracle=oracle, v_max=a.v_max)
    pilot.reset(env)
    obs, _ = env.observe()
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    best = env.next_gate.clone()
    ok = torch.zeros_like(live)
    for t in range(pilot.ref[0].shape[1] + 150):
        act = pilot(env, obs)
        obs, _, _, done, _, info = env.step(act)
        best = torch.where(live & ~done, torch.maximum(best, env.next_gate), best)
        ok |= live & done & info["success"] if "success" in info else ok
        bad = done & (info["crashed"] | info["missed"])
        best = torch.where(live & done & ~bad, env.goal, best)     # a clean finish passed every gate
        live = live & ~done
        if not bool(live.any()):
            break
    return best.cpu(), ok.cpu()


def table(st, best):
    n, G = st.gate_mv.shape[:2]
    k = torch.arange(G)[None].expand(n, -1)
    real = k < st.n_gates[:, None]
    reached = real & (k <= best[:, None])
    passed = real & (k < best[:, None])
    mv = st.gate_mv
    slide = (mv[..., :3] != 0).any(-1)
    amp = mv[..., :3].norm(dim=-1)
    w = mv[..., 3]
    spd = amp * w
    per = torch.where(w > 0, 2 * math.pi / w.clamp(min=1e-6), 0.0)
    rate = lambda m: (round(float(passed[m & reached].float().mean()), 3) if bool((m & reached).any()) else None, int((m & reached).sum()))
    out = dict(still_gates=rate(real & ~slide), sliding_gates=rate(slide))
    out["by_peak_speed"] = {f"{SPEED[j]:g}-{SPEED[j + 1]:g}": rate(slide & (spd >= SPEED[j]) & (spd < SPEED[j + 1])) for j in range(len(SPEED) - 1)}
    out["by_period"] = {f"{PERIOD[j]:g}-{PERIOD[j + 1]:g}": rate(slide & (per >= PERIOD[j]) & (per < PERIOD[j + 1])) for j in range(len(PERIOD) - 1)}
    vert = slide & (mv[..., 2].abs() > 0)
    out["updown"], out["sideways"] = rate(vert), rate(slide & ~vert)
    return out


st = elem_eval.load(a.set)
st = type(st)(**{k: v[:a.n] for k, v in vars(st).items()})
for d in a.difficulty:
    for oracle in (True, False):
        best, ok = fly(st, d, oracle)
        res = dict(set=a.set, pilot="MGateOraclePilot" if oracle else "MGateOraclePilot(no timing)", difficulty=d, courses=len(best),
                   seed=a.seed, v_max=a.v_max, machine=platform.node(), device=a.device, course_success=round(float(ok.float().mean()), 3),
                   **table(st, best))
        print(json.dumps(res), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
