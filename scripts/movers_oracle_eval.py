"""Does timing against moving obstacles pay? (26 Dec 2026, coordinator: movers_hard stays flat at ~60 %.) Flies a movers set (movers_hard by
default) with dronerl.pilot.MoverOraclePilot (fastest plan, over speed caps and start delays, that stays clear of every moving obstacle
at the time it is there) and with the same pilot without timing (first speed cap, no delay). Whole courses, difficulty 0 and 1. Reports
course success, gates passed per gate reached, crash reasons, and the oracle's choices.

    python scripts/movers_oracle_eval.py [--set movers_hard] [--n 256] [--difficulty 0 1] [--out results/elements/movers_oracle.jsonl]
"""
import argparse, collections, json, os, platform, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.course import Reason
from dronerl.env import EnvCfg, RaceEnv
from dronerl.pilot import DodgePilot, HGatePilot, MoverOraclePilot
from dronerl.track import TrackCfg
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--set", default="movers_hard")
p.add_argument("--difficulty", type=float, nargs="+", default=[0.0, 1.0])
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--n", type=int, default=256)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--modes", nargs="+", default=["global", "none"], help="global (speed cap x delay), leg (per-leg time warp), none, dodge (DodgePilot space-time), base (HGatePilot)")
p.add_argument("--v-max", type=float, default=14.0)
p.add_argument("--out", default="results/elements/movers_oracle.jsonl")
a = p.parse_args()

st = elem_eval.load(a.set)
st = type(st)(**{k: v[:a.n] for k, v in vars(st).items()})
for d in a.difficulty:
    for mode in a.modes:
        oracle = mode not in ("none", "base", "dodge")
        n = len(st.n_gates)
        env = RaceEnv(n, a.device, EnvCfg(k_xt=0.05), TrackCfg(layout=st), seed=a.seed, auto_reset=True)
        env.fixed_difficulty = d
        env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
        if mode == "dodge":
            pilot = DodgePilot(v_max=a.v_max)
        elif mode == "base":
            pilot = HGatePilot(v_max=a.v_max)
        else:
            pilot = MoverOraclePilot(oracle=oracle, per_leg=mode == "leg")
        pilot.reset(env)
        obs, _ = env.observe()
        live = torch.ones(n, dtype=torch.bool, device=env.device)
        best = env.next_gate.clone()
        ok = torch.zeros_like(live)
        reason = torch.zeros(n, dtype=torch.long, device=env.device)
        for t in range((pilot.base if mode == "dodge" else pilot.ref)[0].shape[1] * 2 + 150):
            act = pilot(env, obs)
            obs, _, _, done, _, info = env.step(act)
            bad = done & (info["crashed"] | info["missed"])
            best = torch.where(live & ~done, torch.maximum(best, env.next_gate), best)
            best = torch.where(live & done & ~bad, env.goal, best)
            ok |= live & done & info["success"]
            reason = torch.where(live & bad, info["reason"], reason)
            live = live & ~done
            if not bool(live.any()):
                break
        best, ok, reason = best.cpu(), ok.cpu(), reason.cpu()
        reached = int((torch.minimum(best + 1, st.n_gates)).sum()); passed = int(best.sum())
        fails = collections.Counter(Reason(int(r)).name for r in reason if int(r))
        ch = collections.Counter((c[0], c[1]) for c in pilot.choice) if isinstance(getattr(pilot, "choice", None), list) else collections.Counter()
        res = dict(set=a.set, pilot={"global": "MoverOraclePilot", "leg": "MoverOraclePilot(per leg)", "none": "MoverOraclePilot(no timing)", "dodge": "DodgePilot", "base": "HGatePilot"}[mode], v_max=a.v_max, difficulty=d, courses=n, seed=a.seed,
                   machine=platform.node(), device=a.device, course_success=round(float(ok.float().mean()), 3),
                   gate_rate=round(passed / max(reached, 1), 3), fail_reasons=dict(fails),
                   unclear_plans=sum(1 for c in pilot.choice if c[2] > 0) if isinstance(getattr(pilot, "choice", None), list) else None,
                   min_clear_lt0=int((pilot.min_clear < 0).sum()) if hasattr(pilot, "min_clear") else None,
                   choices={f"v{v}_d{dl:g}": k for (v, dl), k in ch.most_common(8)})
        print(json.dumps(res), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
