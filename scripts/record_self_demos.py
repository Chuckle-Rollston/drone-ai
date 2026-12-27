"""Self-imitation demonstrations on moving-obstacle courses (27 Dec 2026, coordinator): fly a knob teacher (sf3b 400) on fresh movers /
movers_hard layouts, once deterministically at s = 1 and `--tries` times with its own exploration noise (std from the checkpoint) at the
knob values in --s, each try with its own physics draw (difficulty 1, as the sweeps). Keep the successful noisy flights on layouts where
the deterministic flight failed, as version-2 flight files (dronerl/flights.py; course motion kept by courses.to_arrays, so demo starts
restore the obstacles), tagged source="policy", info: knob s, try, the deterministic outcome.

Layouts are drawn with the test sets' settings (scripts/elem_eval.py movers 2053 / movers_hard 2059) from other seeds (--seed + batch), so
the test sets stay unseen. Also writes summary.json and analysis.jsonl: per failing layout, how many tries succeeded and, for each success,
whether it took a different line where the deterministic flight crashed (closest approach of its path to the crash point > --line m:
"line") or passed the same place at another time (|dt| > --timing s: "timing"), else "same" (same place, same time: physics / noise).

    python scripts/record_self_demos.py runs/teachers/sf3b_00400.pt --out runs/self_demos/m1 --layouts 512 --tries 16
"""
import argparse, collections, json, math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataclasses
from dronerl.course import Reason
from dronerl.courses import to_arrays
from dronerl.env import EnvCfg, RaceEnv
from dronerl.flights import Flight, save_flight, validate
from dronerl.policies import env_overrides, load_teacher
from dronerl.track import TrackCfg, as_moving, pad_state
import elem_eval

KINDS = {
    "movers": dict(move_share=1.0, move_frac=0.6, vmove_share=1.0, vmove_frac=1.0),
    "movers_hard": dict(move_share=1.0, move_frac=1.0, move_speed=(1.0, 2.0), move_amp=(1.5, 3.5), vmove_share=1.0, vmove_frac=1.0,
                        vmove_amp=(0.8, 1.8), vmove_speed=(1.0, 2.0)),
}

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--out", required=True)
p.add_argument("--layouts", type=int, default=512)
p.add_argument("--batch", type=int, default=64, help="layouts per batch (envs = batch x (1 + tries))")
p.add_argument("--tries", type=int, default=16)
p.add_argument("--s", type=float, nargs="+", default=[1.0, 0.5], help="knob values the tries cycle through")
p.add_argument("--kinds", nargs="+", default=["movers", "movers_hard"])
p.add_argument("--seed", type=int, default=4100)
p.add_argument("--keep", type=int, default=2, help="successful flights kept per failing layout (the first ones)")
p.add_argument("--line", type=float, default=0.5)
p.add_argument("--timing", type=float, default=0.15)
p.add_argument("--no-save", action="store_true", help="statistics only")
p.add_argument("--keep-cls", nargs="*", default=None, help="save only successes of these classes (line, timing, same)")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

net, ck = load_teacher(a.ckpt, a.device)
std = net.log_std.exp().detach()
ov = env_overrides(ck)
tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
ov["route_replan"] = 20                                          # motion sets: live route, as safety_sweep / elem_eval
ecfg = dataclasses.replace(EnvCfg(), **ov)
R1 = 1 + a.tries
tot = collections.Counter()
ana = open(os.path.join(a.out, "analysis.jsonl"), "a")
nb = math.ceil(a.layouts / a.batch)
for b in range(nb):
    kind = a.kinds[b % len(a.kinds)]
    seed = a.seed + b
    st = elem_eval._draw(a.batch, seed, **KINDS[kind])
    st = pad_state(as_moving(st), elem_eval.G)
    L = len(st.n_gates)
    rep = torch.arange(L).repeat_interleave(R1)                   # env e flies layout rep[e]; e % R1 == 0 the deterministic one
    stR = type(st)(**{k: v[rep].clone() for k, v in vars(st).items()})
    n = len(rep)
    tcfg = dataclasses.replace(TrackCfg(layout=stR), **tk) if tk else TrackCfg(layout=stR)
    env = RaceEnv(n, a.device, ecfg, tcfg, seed=seed, auto_reset=False)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
    tri = torch.arange(n, device=env.device) % R1
    det = tri == 0
    sv = torch.tensor(a.s, device=env.device)[(tri - 1).clamp(min=0) % len(a.s)]
    sv = torch.where(det, torch.ones_like(sv), sv)
    env.set_safety(sv)
    obs, _ = env.observe()
    gen = torch.Generator(device=env.device).manual_seed(seed)
    rec = {x: [] for x in ("state", "action", "hist", "next_gate", "steps", "since", "pos")}
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    ok = torch.zeros_like(live)
    reason = torch.zeros(n, dtype=torch.long, device=env.device)
    length = torch.zeros(n, dtype=torch.long, device=env.device)
    final = env.sim.get_state().clone()
    Tmax = int(env.goal.max()) * env.cfg.steps_per_gate + 500
    for t in range(Tmax):
        rec["state"].append(env.sim.get_state().cpu())
        rec["hist"].append(env.hist[:, :4].cpu())
        rec["next_gate"].append(env.next_gate.cpu())
        rec["steps"].append(env.steps.cpu())
        rec["since"].append(env.since_g2.cpu())
        rec["pos"].append(env.sim.pos.cpu())
        with torch.no_grad():
            mu = net.act_mean(obs)
        noise = torch.randn(mu.shape, generator=gen, device=env.device) * std
        act = torch.where(det[:, None], mu, (mu + noise).clamp(-1, 1))
        rec["action"].append(act.cpu())
        obs, _, _, done, _, info = env.step(act)
        end = live & done
        ok |= end & info["success"]
        reason = torch.where(end & (info["crashed"] | info["missed"]), info["reason"], reason)
        final = torch.where(end[:, None], env.sim.get_state(), final)
        length = length + live.long()
        live = live & ~done
        if t % 25 == 24 and not bool(live.any()):
            break
    Rr = {x: torch.stack(v).numpy() for x, v in rec.items()}
    okc, rc, lc = ok.cpu().view(L, R1), reason.cpu().view(L, R1), length.cpu().view(L, R1)
    names = env.sim.state_layout()
    params = env.sim.get_params().cpu().numpy()
    fin = final.cpu().numpy()
    detfail = ~okc[:, 0]
    succ_tries = okc[:, 1:]
    tot["layouts"] += L
    tot["det_fail"] += int(detfail.sum())
    tot["det_fail_rescued"] += int((detfail & succ_tries.any(1)).sum())
    tot["tries_on_failing"] += int(detfail.sum()) * a.tries
    tot["successes_on_failing"] += int(succ_tries[detfail].sum())
    tot[f"{kind}_layouts"] += L
    tot[f"{kind}_det_fail"] += int(detfail.sum())
    tot[f"{kind}_rescued"] += int((detfail & succ_tries.any(1)).sum())
    for s in a.s:
        m = torch.tensor([a.s[(k) % len(a.s)] == s for k in range(a.tries)])
        tot[f"s{s:g}_successes_on_failing"] += int(succ_tries[detfail][:, m].sum())
        tot[f"s{s:g}_tries_on_failing"] += int(detfail.sum()) * int(m.sum())
    for li in torch.nonzero(detfail)[:, 0].tolist():
        e0 = li * R1
        Ld = int(lc[li, 0])
        pc = Rr["pos"][Ld - 1, e0]                                  # the deterministic flight's last position (the crash point)
        kinds_ = []
        kept = 0
        for k in torch.nonzero(succ_tries[li])[:, 0].tolist():
            e = e0 + 1 + k
            Ls = int(lc[li, 1 + k])
            P = Rr["pos"][:Ls, e]
            d = np.linalg.norm(P - pc[None], axis=1)
            j = int(d.argmin())
            cls = "line" if d[j] > a.line else ("timing" if abs(j - (Ld - 1)) * env.cfg.dt > a.timing else "same")
            kinds_.append(dict(try_=k, s=float(sv[e]), closest=round(float(d[j]), 3), dt=round((j - (Ld - 1)) * env.cfg.dt, 3), cls=cls))
            tot[f"cls_{cls}"] += 1
            if a.no_save or kept >= a.keep or (a.keep_cls and cls not in a.keep_cls):
                continue
            S = Rr["state"][:Ls, e]
            cols, off = {}, 0
            for nm, w in names:
                cols[nm] = S[:, off:off + w]
                off += w
            f = Flight(pos=cols["pos"], quat=cols["quat"], vel=cols["vel"], omega=cols["omega"], action=Rr["action"][:Ls, e],
                       course=to_arrays(stR, e), sim_state=S, state_names=[(nm, w) for nm, w in names], sim_params=params[e],
                       hist=Rr["hist"][:Ls, e], next_gate=Rr["next_gate"][:Ls, e], steps=Rr["steps"][:Ls, e], since_last=Rr["since"][:Ls, e],
                       raw=np.zeros((Ls, 8), np.float32), wall=np.arange(Ls) * 0.01, final_state=fin[e], outcome="stopped",
                       gates=int(Rr["next_gate"][:Ls, e].max()), lap=math.nan, source="policy", level=1.0,
                       info=dict(pilot="self", ckpt=a.ckpt, knob=float(sv[e]), try_index=k, seed=seed, kind=kind, layout=li,
                                 det_outcome=Reason(int(rc[li, 0])).name if int(rc[li, 0]) else "timeout", cls=cls))
            validate(f, f"layout {li} try {k}")
            save_flight(os.path.join(a.out, f"self_{kind}_s{seed}_l{li:03d}_t{k:02d}.npz"), f)
            kept += 1
            tot["saved"] += 1
        ana.write(json.dumps(dict(kind=kind, seed=seed, layout=li, det=Reason(int(rc[li, 0])).name if int(rc[li, 0]) else "timeout",
                                  successes=int(succ_tries[li].sum()), tries=a.tries, flights=kinds_)) + "\n")
    ana.flush()
    print(f"batch {b} ({kind}, seed {seed}): det fail {int(detfail.sum())}/{L}, rescued {int((detfail & succ_tries.any(1)).sum())}; "
          f"totals {dict(tot)}", flush=True)
json.dump(dict(ckpt=a.ckpt, tries=a.tries, s=a.s, kinds=a.kinds, seed=a.seed, std=std.tolist(), **tot), open(os.path.join(a.out, "summary.json"), "w"))
print("done", dict(tot))
