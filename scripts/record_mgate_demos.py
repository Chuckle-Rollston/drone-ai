"""Demonstrations of sliding gates by the timing oracle (dronerl.pilot.MGateOraclePilot), as version-2 flight files (dronerl/flights.py)
for behaviour cloning and demo starts (train.py --demos ... --demo-starts / --bc-coef). 26 Dec 2026.

The policies lose sliding gates on timing (mgate_hard: ~57 % of sliding gates passed against 89 % on mgate); the oracle, which plans
through each sliding gate where it will be when the plan gets there, passes them as often as still gates (results/elements/
mgate_feasibility.jsonl). Courses are drawn with sliding gates on every course (mg_gates 0.6, travel 0.5-3 m, period 1.5-4.5 s, a
range covering mgate and mgate_hard) from seeds other than the test sets'. Whole courses from the start. The flight files keep the
gates' motion (courses.to_arrays gate_motion), so demo starts and the rebuilt observations see the gates where they were.

Kept: flights that passed at least one sliding gate. A flight that crashed or missed is cut 0.5 s before its end (outcome "trimmed",
info says the original outcome); a clean one ends 0.3 s after its last gate. Tagged source="policy" (a script is not a person).

    python scripts/record_mgate_demos.py --out runs/mgate_demos/o05 --courses 2048 --difficulty 0.5 --seed 3300
"""
import argparse, json, math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.course import Reason
from dronerl.courses import to_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.flights import Flight, save_flight, validate
from dronerl.pilot import MGateOraclePilot
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--courses", type=int, default=1024)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--difficulty", type=float, default=0.5)
p.add_argument("--seed", type=int, default=3300, help="course and env seed (the mgate / mgate_hard test sets use 2054 / 2060)")
p.add_argument("--v-max", type=float, default=12.0)
p.add_argument("--mg-gates", type=float, default=0.6)
p.add_argument("--travel", type=float, nargs=2, default=(0.5, 3.0))
p.add_argument("--period", type=float, nargs=2, default=(1.5, 4.5))
p.add_argument("--cut", type=float, default=0.5, help="s cut from the end of a crashed / missed flight")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
kept = tried = 0
stats = dict(sliding_reached=0, sliding_passed=0)
for b in range(math.ceil(a.courses / a.batch)):
    seed = a.seed + b
    st = elem_eval._draw(int(a.batch * 1.3), seed, keep=lambda s: (s.gate_mv[..., :3] != 0).any(-1).any(1), mg_share=1.0,
                         mg_gates=a.mg_gates, mg_travel=tuple(a.travel), mg_period=tuple(a.period))
    st = elem_eval._take(st, min(a.batch, len(st.n_gates)))
    n = len(st.n_gates)
    env = RaceEnv(n, a.device, EnvCfg(k_xt=0.05), elem_eval.TrackCfg(layout=st), seed=seed, auto_reset=True)
    env.fixed_difficulty = a.difficulty
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    pilot = MGateOraclePilot(oracle=True, v_max=a.v_max)
    pilot.reset(env)
    obs, _ = env.observe()
    T = pilot.ref[0].shape[1]
    rec = {x: [] for x in ("state", "action", "hist", "next_gate", "steps", "since")}
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    length = torch.zeros(n, dtype=torch.long, device=env.device)
    best = env.next_gate.clone()
    after = torch.full((n,), -1, dtype=torch.long, device=env.device)
    outcome = torch.zeros(n, dtype=torch.long, device=env.device)      # 0 clean, else Reason code (crash / miss)
    final = env.sim.get_state().clone()
    for t in range(T + 150):
        rec["state"].append(env.sim.get_state().cpu())
        rec["hist"].append(env.hist[:, :4].cpu())
        rec["next_gate"].append(env.next_gate.cpu())
        rec["steps"].append(env.steps.cpu())
        rec["since"].append(env.since_g2.cpu())
        act = pilot(env, obs)
        rec["action"].append(act.cpu())
        obs, _, _, done, _, info = env.step(act)
        length = length + live.long()
        bad = done & (info["crashed"] | info["missed"])
        outcome = torch.where(live & bad, info["reason"], outcome)
        best = torch.where(live & ~done, torch.maximum(best, env.next_gate), best)
        best = torch.where(live & done & ~bad, env.goal, best)
        after = torch.where(live & (after < 0) & ((env.next_gate >= env.goal) | (done & ~bad)), t, after)
        end = live & (done | ((after >= 0) & (t - after >= 30)))
        final = torch.where((end & ~done)[:, None], env.sim.get_state(), final)
        final = torch.where((end & done)[:, None], torch.as_tensor(rec["state"][-1], device=env.device), final)
        live = live & ~end
        if not live.any():
            break
    R = {x: torch.stack(v).numpy() for x, v in rec.items()}
    names = env.sim.state_layout()
    params = env.sim.get_params().cpu().numpy()
    G = st.gate_mv.shape[1]
    k = torch.arange(G)[None]
    real = k < st.n_gates[:, None]
    slide = (st.gate_mv[..., :3] != 0).any(-1) & real
    best_c, out_c, len_c = best.cpu(), outcome.cpu(), length.cpu()
    passed_slide = (slide & (k < best_c[:, None])).sum(1)
    stats["sliding_reached"] += int((slide & (k <= best_c[:, None])).sum())
    stats["sliding_passed"] += int(passed_slide.sum())
    for i in range(n):
        tried += 1
        L = int(len_c[i])
        crashed = int(out_c[i]) != 0
        if crashed:
            L -= int(round(a.cut / env.cfg.dt))
        if L < 20 or int(passed_slide[i]) == 0:
            continue
        S = R["state"][:L, i]
        cols, off = {}, 0
        for nm, w in names:
            cols[nm] = S[:, off:off + w]
            off += w
        orig = Reason(int(out_c[i])).name if crashed else ("success" if int(best_c[i]) >= int(st.n_gates[i]) else "stopped")
        fin = R["state"][L, i] if crashed else final[i].cpu().numpy()
        f = Flight(pos=cols["pos"], quat=cols["quat"], vel=cols["vel"], omega=cols["omega"], action=R["action"][:L, i], course=to_arrays(st, i),
                   sim_state=S, state_names=[(nm, w) for nm, w in names], sim_params=params[i], hist=R["hist"][:L, i],
                   next_gate=R["next_gate"][:L, i], steps=R["steps"][:L, i], since_last=R["since"][:L, i], raw=np.zeros((L, 8), np.float32),
                   wall=np.arange(L) * 0.01, final_state=fin, outcome="trimmed" if crashed else "stopped",
                   gates=int(R["next_gate"][:L, i].max()), lap=math.nan, source="policy", level=a.difficulty,
                   info=dict(pilot="MGateOraclePilot", v_max=a.v_max, seed=seed, course_index=i, original_outcome=orig,
                             cut_s=a.cut if crashed else 0.0, sliding_gates=int(slide[i].sum()), sliding_passed=int(passed_slide[i])))
        validate(f, f"course {i}")
        save_flight(os.path.join(a.out, f"mgate_s{seed}_c{i:04d}.npz"), f)
        kept += 1
    print(f"batch {b}: seed {seed}, {n} courses, kept {kept} of {tried}; sliding gates passed {stats['sliding_passed']} of "
          f"{stats['sliding_reached']} reached", flush=True)
json.dump(dict(kept=kept, tried=tried, difficulty=a.difficulty, seed=a.seed, v_max=a.v_max, mg_gates=a.mg_gates, travel=a.travel,
               period=a.period, **stats), open(os.path.join(a.out, "summary.json"), "w"))
print(f"kept {kept} of {tried} flights in {a.out}")
