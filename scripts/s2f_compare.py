"""s2f vs s2e vs student.pt, same machine, same seeds. Each student sees the gates it was built for: student.pt plain gates,
CountStudents numbered orange gates with LED strips (GateLights default mix: 80% lit, 40% flashing) and windowed long frames.
python scripts/s2f_compare.py --out results/s2f_compare.json [--episodes 2000] CKPT ...
Courses: two-gate (seeds 11, 12), long = original sampler 3-12 gates (seed 11), gen2 = the s2f training mix (seed 11),
gaps = gap test 1.2 / 2 / 3 m (seed 11). Nominal physics and lens."""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import CourseCfg
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_eval
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--only", default="")
p.add_argument("--device", default="mps")
a = p.parse_args()
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
MIX = dict(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15)
keep = ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "gate1_rate", "avg_lap_s", "gate_pass_rate", "s_per_gate", "fail_reasons")
E = a.episodes
for ck in a.checkpoints:
    hp = torch.load(ck, map_location="cpu", weights_only=False)["hp"]
    new = hp.get("arch") in ("count", "mem")
    kw = dict(window=True, near=(10, 4), leds=GateLights()) if new else {}
    pol = student_policy(ck, a.device, **kw)
    num = dict(numbers=True) if new else {}
    row = res.setdefault(ck, {})
    row.update(machine=platform.node(), visuals="numbered orange + LEDs" if new else "plain")
    jobs = [(f"two_s{s}", lambda s=s: evaluate(pol, E, 1.0, a.device, s, course_cfg=CourseCfg(**num))) for s in (11, 12)]
    jobs += [("long_s11", lambda: evaluate(pol, E, 1.0, a.device, 11, course_cfg=TrackCfg(**num))),
             ("gen2_s11", lambda: evaluate(pol, E, 1.0, a.device, 11, course_cfg=TrackCfg(**MIX, **num)))]
    for w in (1.2, 2.0, 3.0):
        jobs.append((f"gap{w}_s11", lambda w=w: gap_eval(pol, w, E // 2, device=a.device, seed=11, track_kw=num)[0]))
    for name, fn in jobs:
        if a.only and not any(name.startswith(x) for x in a.only.split(",")):
            continue
        t = time.time()
        r = fn()
        row[name] = {k: r[k] for k in keep + ("through", "cylinder_crash") if k in r} | dict(seconds=round(time.time() - t))
        print(ck, name, json.dumps(row[name]), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
