"""Compare camera students on the same layouts: two-gate and long courses, nominal and randomised conditions, and (for MemStudent)
with the old frames blanked. python scripts/compare_students.py checkpoints/student.pt runs/s2d/best.pt --episodes 2000 --seeds 11 12
Writes one JSON row per (checkpoint, case, course, seed) to --out."""
import argparse, json, os, sys
from dataclasses import replace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.physics import QuadParams
from dronerl.student import student_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--seeds", type=int, nargs="+", default=[11, 12])
p.add_argument("--cases", nargs="+", default=["nominal", "fov", "lat35", "lat50", "blank"])
p.add_argument("--courses", nargs="+", default=["two", "long"])
p.add_argument("--out", default="results/students_compare.jsonl")
p.add_argument("--device", default="mps")
a = p.parse_args()

P = QuadParams()
CASES = {   # name: (params, policy kwargs)
    "nominal": (P, {}),
    "fov": (P, dict(fov=(90.0, 110.0), tilt=(42.0, 48.0), cam_noise=(2.0, 1.0))),   # old Student sees the lens change, not the values
    "lat35": (replace(P, latency=0.035, latency_range=(0.035, 0.035)), {}),
    "lat50": (replace(P, latency=0.050, latency_range=(0.050, 0.050)), {}),
    "blank": (P, dict(blank=True)),
}
for ck in a.checkpoints:
    mem = torch.load(ck, map_location="cpu", weights_only=False)["hp"].get("arch") == "mem"
    for case in a.cases:
        params, kw = CASES[case]
        if not mem and case == "blank":
            continue
        for course in a.courses:
            for seed in a.seeds:
                pol = student_policy(ck, a.device, **kw) if mem else student_policy(ck, a.device)
                if not mem and "fov" in kw:                      # old Student: same lens draws, nothing given to the net
                    from dronerl.student import Sensors
                    reset = pol.reset
                    def reset_fov(env, pol=pol, kw=kw):
                        pol.s = Sensors(env, pol.seed, pol.app, fov=kw["fov"], tilt=kw["tilt"])
                        pol.h = torch.zeros(env.n, pol.net.hp["hidden"], device=env.device)
                        pol.feat, pol.first = pol.net.encode(pol.s.img), True
                    pol.reset = reset_fov
                r = evaluate(pol, a.episodes, 1.0, a.device, seed, params=params, course_cfg=TrackCfg() if course == "long" else None)
                row = dict(checkpoint=ck, case=case, course=course, seed=seed, **{k: r.get(k) for k in (
                    "episodes", "success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "gate_pass_rate", "fail_reasons")})
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
