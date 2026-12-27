"""Knob student at fixed s: success / crash / seconds per gate (or lap for two-gate) per set, mean over seeds, from
results/student_el/full.jsonl (Studio). python scripts/knob_table.py TAG [TAG ...]  (e.g. s4k-s000_best400 s4k-s050_best400 ...)"""
import json, sys
from collections import defaultdict
# The Studio's hostname changed on 27 Dec 2026 ~12:40 (CharlesacStudio -> Charless-Mac-Studio.local); both are the same machine.
STUDIO = ("CharlesacStudio", "Charless-Mac-Studio.local")
tags = sys.argv[1:]
v = defaultdict(lambda: defaultdict(list))
for line in open("results/student_el/full.jsonl"):
    r = json.loads(line)
    if r.get("tag") in tags and r.get("machine") in STUDIO:
        v[r["set"]][r["tag"]].append(r)
SETS = ["two", "long", "gen2", "everything2", "hard", "ldl", "hgate2", "mgate", "movers", "split", "pl3", "family", "level_nopole",
        "gap2.0", "gap3.0"]
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
print("| set | " + " | ".join(f"{t}: success / crash / s per gate" for t in tags) + " |")
print("|---" * (len(tags) + 1) + "|")
for s in SETS:
    if s not in v:
        continue
    cells = []
    for t in tags:
        rs = v[s].get(t, [])
        sp = [r.get("s_per_gate") or (r.get("avg_lap_s") if s == "two" else None) for r in rs]
        sp = [x for x in sp if x]
        cells.append(f"{100 * mean([r['success_rate'] for r in rs]):.1f} / {100 * mean([r['crash_rate'] for r in rs]):.1f} / "
                     f"{mean(sp):.3f}" + ("" if s != "two" else " (lap)"))
    print(f"| {s} | " + " | ".join(cells) + " |")
