"""Reward magnitudes on the dive test set: one episode per course (seed 11, full difficulty) flown by CKPT under an EnvCfg with the dive
attitude terms, summing per episode the total reward, the per-gate bonus and the k_invert_dive / k_spin_dive / k_osc_dive terms.

    python scripts/dive_reward_check.py CKPT --set k_invert_dive=0.3 invert_from=3 k_osc_dive=1 ... [--dive-start]

--dive-start: every episode begins from EnvCfg.dive_start's state before gate 1 (rolled over), to see the terms from there.
"""
import argparse, dataclasses, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--dive-start", action="store_true")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    from dive_eval import load
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.policies import load_policy
    from dronerl.track import TrackCfg
    pol = load_policy(a.checkpoint, a.device)
    kv = {}
    for s in a.set:
        k, v = s.split("=")
        kv[k] = type(getattr(EnvCfg(), k))(float(v))
    st = load()
    tc = TrackCfg(layout=st)
    ov = dict(getattr(pol, "env_overrides", None) or {})
    tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
    if tk:
        tc = dataclasses.replace(tc, **tk)
    if a.dive_start:
        kv["dive_start"] = 1.0
    cfg = dataclasses.replace(EnvCfg(), **ov, **kv)
    n = len(st.n_gates)
    env = RaceEnv(n, a.device, cfg, tc, seed=a.seed, auto_reset=a.dive_start)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    env.auto_reset = False
    obs, _ = env.observe()
    if hasattr(pol, "reset"):
        pol.reset(env)
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    z = lambda: torch.zeros(n, device=env.device)
    tot, gate, inv, spin, osc, ok, crash = z(), z(), z(), z(), z(), z(), z()
    g0 = env.next_gate.clone()
    last = g0.clone()
    for t in range(int(env.goal.max()) * cfg.steps_per_gate + 500):
        ng = env.next_gate.clone()
        obs, _, rew, done, _, info = env.step(pol(env, obs))
        f = live.float()
        tot += rew * f
        gate += cfg.r_gate * (env.next_gate > ng).float() * f
        if hasattr(env, "dive_terms"):
            inv += env.dive_terms[0] * f
            spin += env.dive_terms[1] * f
            osc += env.dive_terms[2] * f
        ok += (info["success"] & live).float()
        crash += ((info["crashed"] | info["missed"]) & live).float()
        last = torch.where(live, env.next_gate, last)
        live = live & ~done
        if t % 25 == 24 and not live.any():
            break
    m = lambda x: round(float(x.detach().mean()), 3)
    out = dict(checkpoint=a.checkpoint, set=a.set, dive_start=a.dive_start, episodes=n, success=m(ok), crash=m(crash), ret=m(tot),
               gate_bonus=m(gate), invert=m(inv), invert_max=round(float(inv.max()), 2), spin_cost=m(spin), osc_cost=m(osc),
               osc_max=round(float(osc.max()), 2), r_crash_full=cfg.r_crash, r_gate=cfg.r_gate)
    adv = (last - g0).cpu()
    out["gates_from_start"] = {int(k): int(v) for k, v in zip(*torch.unique(adv.clamp(max=6), return_counts=True))}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
