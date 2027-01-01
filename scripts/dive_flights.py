"""The owner's dive flights (scripts/fly.py --course dive | dive-practice): what is there, how the dives were flown, and, with --ckpt,
how close a teacher is to them. For runs/dvh_plan.md ("learn from my dives"). Reads only; trains nothing.

    python scripts/dive_flights.py [FOLDER ...]                         # default: flights/dive and flights/dive_practice_*
    python scripts/dive_flights.py --ckpt runs/dv1a/remote/ckpt_01200.pt [--episodes 512] [--device mps]

Per flight: course, flat-gate spacing, outcome (crash reason), gates passed, dive gates passed (of 5), crash time (flight time and
time after gate 1), usable dive samples (demostarts.dive_samples, from 15 m before gate 1 to gate 5, minus the last --doomed seconds
of a crashed flight, as training uses them), speed at gate 1, fastest descent, time from gate 1 to gate 5, rewinds.
Near-miss: a crash with at least 3 of the 5 dive gates passed (the owner's first flights all crashed at or before gate 5).
With --ckpt, on the dive samples only:
  * agreement: the policy's mean action on the rebuilt observations (flights.observations, the run's route settings) against the
    pilot's action: RMSE and correlation per axis (thrust, roll, pitch, yaw rate);
  * demo starts: episodes reset into the pilot's dive states (DemoStarts, base 0, dive weight 1) and flown by the policy at full
    difficulty: share that complete the dive, succeed, crash.
"""
import argparse, glob, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.demostarts import DemoStarts, dive_gate_columns, dive_samples, usable
from dronerl.flights import load_flights, observations

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def summary(name, f, doomed=0.25):
    cols = dive_gate_columns(f.course)
    out = dict(file=os.path.relpath(name, ROOT), course=f.course.get("name") or f.info.get("course", ""), source=f.source,
               outcome=f.outcome, gates=f"{f.gates}/{f.n_gates}", rewinds=int(f.info.get("rewinds", 0)),
               end_s=round(len(f) * 0.01, 2), dive_samples=int((dive_samples(f) & usable(f, doomed)).sum()))
    if cols.any():
        j1, j5 = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))
        flat = np.nonzero(np.abs(np.asarray(f.course.get("gate_pitch", np.zeros(len(cols))))) > 1.0)[0]
        if len(flat) >= 2:
            out["spacing_m"] = round(float(f.course["gate_pos"][flat[0], 2] - f.course["gate_pos"][flat[1], 2]), 2)
        ng = np.asarray(f.next_gate)
        out["dive_gates_passed"] = int(np.clip(f.gates - j1, 0, 5))
        out["dive_done"] = bool(f.gates > j5)
        out["near_miss"] = (not out["dive_done"]) and out["dive_gates_passed"] >= 3 and f.outcome not in ("success", "stopped", "disarmed")
        t1 = int(np.argmax(ng > j1)) if f.gates > j1 else None
        t5 = int(np.argmax(ng > j5)) if f.gates > j5 else None
        if t1:
            out["end_after_gate1_s"] = round((len(f) - t1) * 0.01, 2)
            out["v_gate1"] = round(float(np.linalg.norm(f.vel[t1])), 2)
            seg = f.vel[t1:t5 or len(f)]
            out["max_descent"] = round(float(-seg[:, 2].min()), 2)
        if t1 and t5:
            out["t_dive"] = round((t5 - t1) * 0.01, 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="*")
    p.add_argument("--ckpt", default="")
    p.add_argument("--source", default="human", help="human | policy | any")
    p.add_argument("--episodes", type=int, default=512)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="cpu")
    p.add_argument("--doomed", type=float, default=0.25, help="seconds cut from the end of a crashed flight (train.py --demo-doomed)")
    p.add_argument("--json", default="", help="also write the results here")
    a = p.parse_args()
    folders = a.folders or [d for d in [os.path.join(ROOT, "flights", "dive")] + sorted(glob.glob(os.path.join(ROOT, "flights", "dive_practice_*")))
                            if os.path.isdir(d)]
    if not folders:
        sys.exit("no dive flights yet (flights/dive, flights/dive_practice_*)")
    names, flights = [], []
    for d in folders:
        n, f = load_flights(d)
        names += n
        flights += f
    keep = [i for i, f in enumerate(flights) if a.source == "any" or f.source == a.source]
    names, flights = [names[i] for i in keep], [flights[i] for i in keep]
    if not flights:
        sys.exit(f"no {a.source} flights in {folders}")
    rows = [summary(n, f, a.doomed) for n, f in zip(names, flights)]
    for r in rows:
        print(json.dumps(r))
    done = [r for r in rows if r.get("dive_done")]
    res = dict(flights=len(rows), dives_completed=len(done), near_misses=sum(bool(r.get("near_miss")) for r in rows), successes=sum(r["outcome"] == "success" for r in rows),
               courses=len({r["course"] for r in rows}), dive_samples=sum(r["dive_samples"] for r in rows),
               dive_seconds=round(sum(r["dive_samples"] for r in rows) / 100, 1))
    for k in ("v_gate1", "max_descent", "t_dive"):
        v = [r[k] for r in (done or rows) if k in r]
        if v:
            res[k + "_median"] = float(np.median(v))
    print("TOTAL", json.dumps(res))
    if a.ckpt:
        res["ckpt"] = a.ckpt
        res.update(check_policy(a, flights))
        print("POLICY", json.dumps({k: res[k] for k in res if k not in ("flights",)}))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(rows=rows, total=res), fh, indent=1)


@torch.no_grad()
def check_policy(a, flights):
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.policies import load_policy
    from dronerl.track import TrackCfg, dive_gates
    pol = load_policy(a.ckpt, a.device)
    ov = dict(getattr(pol, "env_overrides", None) or {})
    tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min", "ref_points") if k in ov}
    ecfg = EnvCfg(**ov)
    legs = (max(5, *(int(f.course.get("leg_cyl", 2)) for f in flights)), max(2, *(int(f.course.get("leg_box", 1)) for f in flights)))
    out = {}
    # agreement on the recorded dive states
    obs = observations(flights, "cpu", ecfg, track_kw=tk, legs=legs)
    O, A = [], []
    for (o, _), f in zip(obs, flights):
        m = torch.as_tensor(dive_samples(f))
        O.append(o[m])
        A.append(torch.as_tensor(f.action)[m])
    O, A = torch.cat(O).to(a.device), torch.cat(A)
    if len(O):
        net = getattr(pol, "net", None)
        P = (net.act_mean(O) if net is not None else torch.cat([pol(None, O[i:i + 1]) for i in range(len(O))])).clamp(-1, 1).cpu()
        for j, ax in enumerate(("thrust", "roll", "pitch", "yaw")):
            out[f"rmse_{ax}"] = round(float((P[:, j] - A[:, j]).square().mean().sqrt()), 3)
            c = np.corrcoef(P[:, j].numpy(), A[:, j].numpy())[0, 1] if A[:, j].std() > 1e-6 and P[:, j].std() > 1e-6 else float("nan")
            out[f"corr_{ax}"] = round(float(c), 3)
    # demo starts into the pilot's dive states
    E = a.episodes
    env = RaceEnv(E, a.device, ecfg, TrackCfg(gen=1, pad_gates=max(f.n_gates for f in flights), leg_cyl=legs[0], leg_box=legs[1], dive_share=1e-6, **tk),
                  seed=a.seed, auto_reset=False)
    env.fixed_difficulty = 1.0
    env.demo = DemoStarts(flights, env.device, env.course.cols, env.sim.get_state().shape[1], legs=legs, gap_weight=0.0, base=0.0,
                          dive_weight=1.0, doomed=a.doomed)
    env.demo_prob = 1.0
    env.reset_mask(torch.ones(E, dtype=torch.bool, device=env.device))
    if hasattr(pol, "reset"):
        pol.reset(env)
    dg = dive_gates(env.course.state)
    G = dg.shape[1]
    last = (G - 1 - torch.flip(dg.long(), [1]).argmax(1))                       # column of each env's dive gate 5
    o, _ = env.observe()
    live = torch.ones(E, dtype=torch.bool, device=env.device)
    succ, crash, dive_done = (torch.zeros(E, dtype=torch.bool, device=env.device) for _ in range(3))
    for _ in range(1500):
        o, _, _, done, timeout, info = env.step(pol(env, o))
        dive_done |= live & (env.next_gate > last)
        succ |= live & done & info["success"]
        crash |= live & done & (info["crashed"] | info["missed"])
        live &= ~done
        if not bool(live.any()):
            break
    out.update(demo_episodes=E, demo_dive_completed=round(float(dive_done.float().mean()), 4),
               demo_success=round(float(succ.float().mean()), 4), demo_crash=round(float(crash.float().mean()), 4))
    return out


if __name__ == "__main__":
    main()
