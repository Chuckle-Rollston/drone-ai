"""Fine safety-knob sweep of a knob camera student (27 Dec 2026): two-gate, level no-pole and generator-2 long courses at s = 0.0, 0.1,
..., 1.0 (seed 11, N episodes each, Studio). Writes a markdown table (success / crash % / s per gate; two-gate: lap time) and a jsonl.
python scripts/knob_fine.py CKPT --out results/student_el/knob_fine_s4k.md [--n 512] [--seed 11]"""
import argparse, json, os, platform, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from dronerl.course import CourseCfg
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=512)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
built = [gap_course(None, v) for v in range(8)]
level = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
SETS = {"two-gate": CourseCfg(numbers=True), "level no-pole": TrackCfg(layout=level, numbers=True),
        "gen-2 long": TrackCfg(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15, numbers=True)}
S = [round(0.1 * i, 1) for i in range(11)]
res = {}
with open(a.out.replace(".md", ".jsonl"), "a") as fh:
    for s in S:
        for name, cfg in SETS.items():
            pol = student_policy(a.checkpoint, a.device, safety=s, window=True, near=(10, 4), leds=GateLights())
            assert pol.net.hp.get("knob"), "not a knob student"
            r = evaluate(pol, a.n, 1.0, a.device, a.seed, course_cfg=cfg)
            r = r[0] if isinstance(r, tuple) else r
            res[s, name] = r
            fh.write(json.dumps(dict(checkpoint=a.checkpoint, safety=s, set=name, seed=a.seed, episodes=a.n, machine=platform.node(),
                                     **{k: r.get(k) for k in ("success_rate", "crash_rate", "s_per_gate", "avg_lap_s", "avg_top_speed")})) + "\n")
            print(s, name, r["success_rate"], r["crash_rate"], r.get("s_per_gate"), r.get("avg_lap_s"), flush=True)
with open(a.out, "w") as fh:
    fh.write(f"# Fine knob sweep: {a.checkpoint}\n\nSeed {a.seed}, {a.n} episodes per cell, {platform.node()}. Cells: success % / crash % / "
             "seconds per gate (two-gate: average lap time of the successful flights, s).\n\n| s | " + " | ".join(SETS) + " |\n|---" * 1
             + "|---" * len(SETS) + "|\n")
    for s in S:
        cells = []
        for name in SETS:
            r = res[s, name]
            t = f"lap {r['avg_lap_s']:.3f}" if name == "two-gate" else f"{r['s_per_gate']:.3f}"
            cells.append(f"{100 * r['success_rate']:.1f} / {100 * r['crash_rate']:.1f} / {t}")
        fh.write(f"| {s:.1f} | " + " | ".join(cells) + " |\n")
