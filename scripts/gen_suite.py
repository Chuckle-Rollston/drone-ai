"""Evaluation suite for the generator / moving-obstacle runs (l1v onward). For one checkpoint, all at difficulty 1:
  old_hard_s11/s12   random 3-12 gate courses of the original sampler, with gap use (scripts/gap_usage.report)
  g24_s13            24 gates (1000 episodes)
  dense_s11          original sampler with 5 / 2 slots per leg (as l1u was trained)
  empty_s11          the old_hard_s11 layouts with every obstacle switched off
  gen2_s11/s12       generator 2 mix (TrackCfg.gen = 1), success per density class
  moving_s11/s12     generator 2 with every course's obstacles moving where they fit (move_share 1)
  gaps_s11           the gap test courses, 1.2 / 1.5 / 2 / 3 m
python scripts/gen_suite.py CKPT --out results/gen/NAME.json [--episodes 2000] [--only old_hard,gaps] [--replan N]
"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_usage import report
from dronerl.coursegen import DENSITY
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_eval
from dronerl.policies import load_policy
from dronerl.track import Track, TrackCfg, TrackState

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--only", default="")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--replan", type=int, default=None, help="route policies: live route every N steps (EnvCfg.route_replan; 0 = off). "
               "Default: as the checkpoint was trained")
a = p.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
res["checkpoint"], res["machine"] = a.checkpoint, platform.node()
pol = load_policy(a.checkpoint, a.device)
if a.replan is not None and getattr(pol, "env_overrides", None):
    pol.env_overrides["route_replan"] = a.replan
    pol.env_overrides.pop("route_replan_cap", None)
res["route_replan"] = (getattr(pol, "env_overrides", None) or {}).get("route_replan", 0)
E = a.episodes
G2 = dict(gen=1, leg_cyl=5, leg_box=2)
keep = ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "s_per_gate", "avg_lap_s", "gate_pass_rate", "fail_reasons")


def save():
    json.dump(res, open(a.out, "w"), indent=1)


def want(name):
    return not a.only or any(name.startswith(x) for x in a.only.split(","))


def gen2(seed, **extra):
    r, tr, env, ok, lap = evaluate(pol, E, 1.0, a.device, seed, course_cfg=TrackCfg(**G2, **extra), record=True)
    dens = env.course.gen_stats["info"]["density"].cpu()
    out = {k: r[k] for k in keep}
    out["by_density"] = {DENSITY[k]: dict(n=int((dens == k).sum()), success=float(ok[dens == k].float().mean())) for k in range(4)}
    st = env.course.state
    if getattr(st, "cyl_mv", None) is not None:
        mv = torch.cat((st.cyl_mv, st.box_mv), 1)[..., :2].norm(dim=-1) > 0
        on = torch.cat((st.cyl_on, st.box_on), 1)
        out["moving_obstacles_per_course"] = float((mv & on).sum(1).float().mean())
        out["obstacles_per_course"] = float(on.sum(1).float().mean())
    return out


jobs = []
for s in (11, 12):
    jobs.append((f"old_hard_s{s}", lambda s=s: report(pol, E, s, 0, a.device)))
jobs.append(("g24_s13", lambda: report(pol, min(E, 1000), 13, 24, a.device)))
jobs.append(("dense_s11", lambda: report(pol, E, 11, 0, a.device, track_kw=dict(leg_cyl=5, leg_box=2))))


def empty():
    tr = Track(E, "cpu", TrackCfg(), seed=1000 + 11)          # as scripts/empty_diag.py: same layouts, obstacles off
    st = tr.sample(torch.ones(E))
    off = TrackState(**vars(st))
    off.cyl_on, off.box_on = torch.zeros_like(st.cyl_on), torch.zeros_like(st.box_on)
    r = evaluate(pol, E, 1.0, a.device, 11, course_cfg=TrackCfg(layout=off))
    return {k: r[k] for k in keep}


jobs.append(("empty_s11", empty))
for s in (11, 12):
    jobs.append((f"gen2_s{s}", lambda s=s: gen2(s)))
for s in (11, 12):
    jobs.append((f"moving_s{s}", lambda s=s: gen2(s, move_share=1.0)))


def gaps():
    out = {}
    for w in (1.2, 1.5, 2.0, 3.0):
        r, _ = gap_eval(pol, w, E, device=a.device, seed=11)
        out[str(w)] = {k: r[k] for k in ("success_rate", "through", "avg_lap_s", "cylinder_crash")}
    return out


jobs.append(("gaps_s11", gaps))
for name, fn in jobs:
    if not want(name):
        continue
    t = time.time()
    res[name] = fn()
    res[name]["seconds"] = round(time.time() - t)
    print(name, json.dumps(res[name]), flush=True)
    save()
