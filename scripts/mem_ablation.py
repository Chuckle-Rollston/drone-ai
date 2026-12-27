"""Memory ablation table (27 Dec 2026): success % with and without old still frames (student_el_eval --blank), per tag and set,
mean over seeds, rows of one machine. python scripts/mem_ablation.py [FILE] [--machine studio|m1max]"""
import json, sys
from collections import defaultdict
f = next((x for x in sys.argv[1:] if x.endswith(".jsonl")), "results/student_el_mem/full.jsonl")
d = defaultdict(list)
for l in open(f):
    r = json.loads(l)
    d[(r["tag"], r["set"], bool(r.get("blank")))].append(100 * r["success_rate"])
tags = sorted({k[0] for k in d}); sets = ["two", "long", "gen2", "everything2", "level_nopole"]
print("| tag | " + " | ".join(f"{s}: normal / blank (diff)" for s in sets) + " |"); print("|---" * (len(sets) + 1) + "|")
m = lambda x: sum(x) / len(x) if x else float("nan")
for t in tags:
    cells = []
    for s in sets:
        a, b = m(d[(t, s, False)]), m(d[(t, s, True)])
        cells.append(f"{a:.1f} / {b:.1f} ({a - b:+.1f})")
    print(f"| {t} | " + " | ".join(cells) + " |")
