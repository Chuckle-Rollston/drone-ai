"""Pick the best checkpoint among runs from results/student_el/full.jsonl (Studio): equal-weight mean, over seeds, of pl3 element,
split-S element, two-gate, gaps 2/3 m, level no-pole, horizontal-gate pass, loop-de-loop completion, everything2 gate pass and hairpin.
Prints 'PATH TAG SCORE' of the winner (tag RUN_bestN -> runs/RUN/best.pt, RUN_lastN -> runs/RUN/last.pt), then all scores to stderr.
python scripts/pick_student.py RUN [RUN ...]"""
import json, re, sys
from collections import defaultdict
# The Studio's hostname changed on 27 Dec 2026 ~12:40 (CharlesacStudio -> Charless-Mac-Studio.local); both are the same machine.
STUDIO = ("CharlesacStudio", "Charless-Mac-Studio.local")

runs = sys.argv[1:]
v = defaultdict(lambda: defaultdict(list))
for line in open("results/student_el/full.jsonl"):
    r = json.loads(line)
    t = r.get("tag", "")
    m = re.match(r"(.+)_(best|last)(\d+)$", t)
    if not m or m.group(1) not in runs or r.get("machine") not in STUDIO:
        continue
    s = r["set"]
    pick = {("pl3", "elem"): r.get("element_rate"), ("split", "elem"): r.get("element_rate"), ("two", "s"): r.get("success_rate"),
            ("gap2.0", "s"): r.get("success_rate"), ("gap3.0", "s"): r.get("success_rate"), ("level_nopole", "s"): r.get("success_rate"),
            ("hgate2", "hg"): (r.get("hgate") or {}).get("rate"), ("ldl", "ldl"): (r.get("ldl") or {}).get("rate"),
            ("everything2", "gpr"): r.get("gate_pass_rate"), ("hard", "hp"): (r.get("hairpin") or {}).get("rate")}
    for (ss, f), x in pick.items():
        if ss == s and x is not None:
            v[t][(ss, f)].append(x)
best = None
for t, d in v.items():
    if len(d) < 10:
        print(f"{t}: incomplete ({len(d)}/10)", file=sys.stderr)
        continue
    sc = sum(sum(x) / len(x) for x in d.values()) / len(d)
    print(f"{t}: {sc:.4f}", file=sys.stderr)
    if best is None or sc > best[1]:
        best = (t, sc)
if best is None:
    sys.exit(1)
m = re.match(r"(.+)_(best|last)(\d+)$", best[0])
print(f"runs/{m.group(1)}/{m.group(2)}.pt {best[0]} {best[1]:.4f}")
