"""Does the policy fly through gaps between obstacles or around them? Fixed 6-gate test courses (dronerl/gaps.py) with two
cylinders flanking the straight line of every leg after the first, at several gap widths, plus the same courses without
obstacles as a control. Reports per width: share of pairs passed through the gap, success, crash rate, lap time.
python scripts/gap_test.py checkpoints/teacher_long.pt [--episodes 2000] [--seed 11] [--json out.json] [--write media/courses/gaps]"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import save
from dronerl.gaps import gap_eval
from dronerl.physics import params_from
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--episodes", type=int, default=2000, help="per width")
p.add_argument("--widths", default="1.2,1.5,2,3,none")
p.add_argument("--variants", type=int, default=8, help="different courses per width, flown in turn")
p.add_argument("--difficulty", type=float, default=1.0, help="physics randomisation and start jitter; the layout is fixed")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields")
p.add_argument("--json", default=None)
p.add_argument("--write", default=None, help="also write the courses as JSON files with top views into this folder")
a = p.parse_args()

policy = load_policy(a.checkpoint, a.device)
params = params_from(a.phys)
rows = {}
for w in a.widths.split(","):
    width = None if w == "none" else float(w)
    r, built = gap_eval(policy, width, a.episodes, a.variants, a.difficulty, a.device, a.seed, params)
    if a.write:
        from dronerl.video import top_view
        os.makedirs(a.write, exist_ok=True)
        for v, (s, _) in enumerate(built):
            name = f"gap_{w}_v{v}"
            save(s, os.path.join(a.write, name + ".json"), name, marks=False)
            if v == 0:
                top_view(s, TrackCfg(), f"gap {w} m").save(os.path.join(a.write, name + ".png"))
    row = dict(width=w, episodes=a.episodes, success=r["success_rate"], crash=r["crash_rate"], cylinder_crash=r["cylinder_crash"],
               lap=r["avg_lap_s"], s_per_gate=r.get("s_per_gate"), pairs_reached=r["pairs_reached"], fail_reasons=r["fail_reasons"],
               through=r["through"], median_abs_offset=r["median_abs_offset"])
    rows[w] = row
    print(f"gap {w:>4}  success {100 * row['success']:5.1f}%  crash {100 * row['crash']:5.1f}% (cylinders {100 * row['cylinder_crash']:4.1f}%)  "
          f"lap {row['lap'] or float('nan'):5.2f} s  pairs reached {row['pairs_reached']:5d}  through the gap {100 * row['through']:5.1f}%  "
          f"median |offset| {row['median_abs_offset'] or float('nan'):.2f} m" + ("  (control: no obstacles, 'through' = within a 2 m gap)" if width is None else ""), flush=True)
if a.json:
    json.dump(dict(checkpoint=a.checkpoint, seed=a.seed, difficulty=a.difficulty, phys=a.phys, rows=rows), open(a.json, "w"), indent=1)
