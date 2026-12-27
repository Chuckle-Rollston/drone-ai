"""Evaluate a checkpoint over randomised episodes.
python scripts/evaluate.py checkpoints/teacher.pt [--episodes 100] [--difficulty 1.0] [--seed 12345] [--json out.json]"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import track_cfg
from dronerl.evaluate import evaluate
from dronerl.physics import params_from
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--difficulty", type=float, default=1.0, help="0 = no obstacles or randomisation, 1 = everything")
p.add_argument("--seed", type=int, default=12345)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--json", default=None)
p.add_argument("--long", action="store_true", help="long courses of 3 to 12 gates instead of the two-gate course")
p.add_argument("--gates", type=int, default=0, help="long courses with exactly this many gates")
p.add_argument("--course", default=None, help="fly this course file (scripts/make_courses.py) in every episode")
p.add_argument("--marks", action="store_true", help="long courses: rainbow gates with symbols; a course file decides for itself")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 tw_range=3,10")
a = p.parse_args()
r = evaluate(load_policy(a.checkpoint, a.device), a.episodes, a.difficulty, a.device, a.seed,
             course_cfg=track_cfg(a.course) if a.course else TrackCfg(fixed_gates=a.gates, marks=a.marks) if a.long or a.gates else None,
             params=params_from(a.phys))
pct = lambda x: f"{100 * x:.1f}%"
print(f"episodes       {r['episodes']} (difficulty {r['difficulty']}, seed {a.seed})")
for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "gate1_rate"):
    print(f"{k:14s} {pct(r[k])}")
print("lap time       " + (f"avg {r['avg_lap_s']:.2f} s, best {r['best_lap_s']:.2f} s (start to last gate, successful episodes)" if r["avg_lap_s"] else "n/a"))
if "gates_avg" in r:
    print(f"gates          {r['gates_passed_avg']:.1f} of {r['gates_avg']:.1f} passed on average, {pct(r['gate_pass_rate'])} chance per gate" + (f", {r['s_per_gate']:.2f} s per gate" if r["s_per_gate"] else ""))
    print("by length      " + ", ".join(f"{k} gates {pct(v)}" for k, v in r["success_by_gates"].items()))
print(f"top speed      avg {r['avg_top_speed']:.1f} m/s, max {r['max_top_speed']:.1f} m/s")
names = {1: "gate frame", 2: "cylinder", 3: "box", 4: "ground", 5: "bounds", 6: "missed gate", 7: "backwards", 0: "timeout"}
print("failures       " + (", ".join(f"{names[k]} {v}" for k, v in r["fail_reasons"].items()) or "none"))
if a.json:
    json.dump(r, open(a.json, "w"), indent=1)
