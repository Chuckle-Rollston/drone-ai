"""Demonstrations of horizontal gates by the scripted pilot (dronerl.pilot.HGatePilot), as version-2 flight files (dronerl/flights.py) for
behaviour cloning and demo starts (train.py --demos ... --demo-starts / --bc-coef). 25 Dec 2026.

Courses are drawn like the hgate2 test set (scripts/elem_eval.py) but from other seeds. Each flight starts from a warm-up start
(EnvCfg.hg_start = 1: 8-15 m before the course's first horizontal gate at 6-10 m/s) and the pilot flies that gate, its exit and the
gate after it; recording stops when the episode ends, when the pilot's plan runs out, or 0.3 s after the gate after it. Flights that
passed the horizontal gate are kept (--keep-failures: all). Tagged source="policy" (a script is not a person).

    python scripts/record_hgate_demos.py --out runs/hgate_demos --courses 2048 --difficulty 0.5 --seed 3100
"""
import argparse, json, math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.courses import to_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.flights import Flight, save_flight, validate
from dronerl.pilot import HGatePilot
from dronerl.track import TrackCfg, hgates
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--courses", type=int, default=1024)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--difficulty", type=float, default=0.5)
p.add_argument("--seed", type=int, default=3100, help="course and env seed (the hgate2 test set uses 2056)")
p.add_argument("--v-max", type=float, default=14.0)
p.add_argument("--keep-failures", action="store_true")
p.add_argument("--dive", action="store_true", help="25 Dec: courses with a diving horizontal gate (hg_climb 0, hg_gates 0.6), started before it")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
kept = tried = 0
for b in range(math.ceil(a.courses / a.batch)):
    seed = a.seed + b
    if a.dive:      # dives follow a climb: courses with a diving horizontal gate, warm-started before it (EnvCfg.hg_start_dive)
        st = elem_eval._draw(int(a.batch * 8), seed, keep=lambda s: (hgates(s) & (s.gate_pitch < 0)).any(1), hg_share=1.0, hg_gates=0.6, hg_climb=0.0)
    else:
        st = elem_eval._draw(int(a.batch * 1.4), seed, keep=lambda s: hgates(s).any(1), hg_share=1.0, hg_gates=0.35)
    st = elem_eval._take(st, min(a.batch, len(st.n_gates)))
    n = len(st.n_gates)
    env = RaceEnv(n, a.device, EnvCfg(dive_shape=True, hg_start=1.0, hg_start_dive=1.0 if a.dive else 0.0, k_xt=0.05), TrackCfg(layout=st), seed=seed, auto_reset=True)
    env.fixed_difficulty = a.difficulty
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    k = env.next_gate.clone()
    pilot = HGatePilot(v_max=a.v_max, segment=True)
    pilot.reset(env)
    obs, _ = env.observe()
    T = pilot.ref[0].shape[1]
    rec = {x: [] for x in ("state", "action", "hist", "next_gate", "steps", "since")}
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    length = torch.zeros(n, dtype=torch.long, device=env.device)
    after = torch.full((n,), -1, dtype=torch.long, device=env.device)
    outcome = torch.zeros(n, dtype=torch.long, device=env.device)      # 0 trimmed, else Reason code (crash / miss)
    final = env.sim.get_state().clone()
    for t in range(T + 40):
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
        after = torch.where(live & (after < 0) & (env.next_gate > k + 1), t, after)
        end = live & (done | ((after >= 0) & (t - after >= 30)) | torch.tensor(t >= T - 1, device=env.device))
        final = torch.where((end & ~done)[:, None], env.sim.get_state(), final)
        final = torch.where((end & done)[:, None], torch.as_tensor(rec["state"][-1], device=env.device), final)
        live = live & ~end
        if not live.any():
            break
    R = {x: torch.stack(v).numpy() for x, v in rec.items()}
    names = env.sim.state_layout()
    params = env.sim.get_params().cpu().numpy()
    passed = torch.as_tensor(R["next_gate"]).max(0).values.to(env.device) > k
    for i in range(n):
        tried += 1
        L = int(length[i])
        if L < 20 or not (bool(passed[i]) or a.keep_failures):
            continue
        S = R["state"][:L, i]
        cols, off = {}, 0
        for nm, w in names:
            cols[nm] = S[:, off:off + w]
            off += w
        from dronerl.course import Reason
        oc = Reason(int(outcome[i])).name if int(outcome[i]) else "trimmed"
        f = Flight(pos=cols["pos"], quat=cols["quat"], vel=cols["vel"], omega=cols["omega"], action=R["action"][:L, i], course=to_arrays(st, i),
                   sim_state=S, state_names=[(nm, w) for nm, w in names], sim_params=params[i], hist=R["hist"][:L, i],
                   next_gate=R["next_gate"][:L, i], steps=R["steps"][:L, i], since_last=R["since"][:L, i], raw=np.zeros((L, 8), np.float32),
                   wall=np.arange(L) * 0.01, final_state=final[i].cpu().numpy(), outcome=oc, gates=int(R["next_gate"][:L, i].max()),
                   lap=math.nan, source="policy", level=a.difficulty,
                   info=dict(pilot="HGatePilot", v_max=a.v_max, warm_start="hg_start 8-15 m, 6-10 m/s", seed=seed, course_index=i,
                             hgate=int(k[i]), passed_hgate=bool(passed[i])))
        validate(f, f"course {i}")
        save_flight(os.path.join(a.out, f"hgate_s{seed}_c{i:04d}.npz"), f)
        kept += 1
    print(f"batch {b}: seed {seed}, {n} courses, kept {kept} of {tried}", flush=True)
json.dump(dict(kept=kept, tried=tried, difficulty=a.difficulty, seed=a.seed, v_max=a.v_max), open(os.path.join(a.out, "summary.json"), "w"))
print(f"kept {kept} of {tried} flights in {a.out}")
