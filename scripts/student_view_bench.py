"""Student camera cost per frame (Sensors._shoot, 96 px, 2x2 supersampled), with and without number signs and LED strips.
python scripts/student_view_bench.py [--envs 512 1024] [--reps 20] --out results/student_view_bench.json"""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import CourseCfg
from dronerl.env import RaceEnv
from dronerl.student import GateLights, Sensors
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, nargs="+", default=[512, 1024])
p.add_argument("--reps", type=int, default=20)
p.add_argument("--device", default="mps")
p.add_argument("--out", default=None)
a = p.parse_args()
sync = torch.mps.synchronize if a.device == "mps" else (lambda: None)
MIX = dict(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15)
res = dict(machine=platform.node(), rows=[])
for n in a.envs:
    for course, window in (("two-gate", False), ("s2f-long", True)):
        for vis in ("plain", "numbers", "numbers+leds") + (("numbers+leds near 10/4", "numbers+leds near 8/3") if window else ()):
            num = vis != "plain"
            near = tuple(int(x) for x in vis.split()[-1].split("/")) if "near" in vis else None
            cfg = (CourseCfg(numbers=num) if course == "two-gate" else TrackCfg(**MIX, numbers=num))
            env = RaceEnv(n, a.device, course_cfg=cfg, seed=1)
            env.fixed_difficulty = 1.0
            env.reset_mask(torch.ones(n, dtype=torch.bool, device=env.device))
            s = Sensors(env, seed=2, window=window, fov=(90, 110), tilt=(42, 48), memory=False,
                        leds=GateLights(p_on=1.0, p_flash=1.0) if "leds" in vis else None, near=near)
            for _ in range(3):
                s._shoot()
            sync()
            t = time.time()
            for _ in range(a.reps):
                s._shoot()
            sync()
            ms = (time.time() - t) / a.reps * 1000
            row = dict(envs=n, course=course, window=window, visuals=vis, ms_per_frame=round(ms, 1), ms_per_step=round(ms / 2, 1))
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
            del s, env
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
