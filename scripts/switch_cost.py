"""Teacher-switch cost vs sliding-gate perception (27 Dec 2026): per-checkpoint curve evals (results/student_el/curve.jsonl, Studio,
seed 11) of arms that started from the same student, split into non-sliding sets and the sliding-gate set itself.
python scripts/switch_cost.py START_TAG CONTROL[,CONTROL] ARM [ARM ...] [--hg]
--hg (27 Dec, sf3h): adds horizontal gates -- the hgate element rate inside everything2, and the hgate2 set (all / climbing) from
results/student_el_hg/full.jsonl (seed 11, per checkpoint) -- and the mean of every other metric (MGATE included) as NON-HGATE mean."""
import json, sys
from collections import defaultdict
# The Studio's hostname changed on 27 Dec 2026 ~12:40 (CharlesacStudio -> Charless-Mac-Studio.local); both are the same machine.
STUDIO = ("CharlesacStudio", "Charless-Mac-Studio.local")

M = {"e2 gpr": ("everything2", lambda r: r["gate_pass_rate"]), "ldl": ("ldl", lambda r: r["ldl"]["rate"]),
     "hairpin": ("hard", lambda r: r["hairpin"]["rate"]), "split el": ("split", lambda r: r["element_rate"]),
     "two": ("two", lambda r: r["success_rate"]), "level": ("level_nopole", lambda r: r["success_rate"]),
     "movers": ("movers", lambda r: r["success_rate"]), "MGATE pass": ("mgate", lambda r: r["mgate"]["rate"])}
HG = "--hg" in sys.argv
sys.argv = [x for x in sys.argv if x != "--hg"]
if HG:
    M.update({"hgate e2": ("everything2", lambda r: r["hgate"]["rate"]), "HG2 all": ("hgate2", lambda r: r["hgate"]["rate"]),
              "HG2 climb": ("hgate2", lambda r: r["hgate"]["climb"]["rate"])})
FOCUS = ["hgate e2", "HG2 all", "HG2 climb"] if HG else ["MGATE pass"]
MEAN = "NON-HGATE mean" if HG else "NON-SLIDING mean"
NONSLIDE = [k for k in M if k not in FOCUS]
v = defaultdict(dict)
import os
files = ["results/student_el/curve.jsonl"] + (["results/student_el_hg/full.jsonl"] if HG and os.path.exists("results/student_el_hg/full.jsonl") else [])
for line in (l for f in files for l in open(f)):
    r = json.loads(line)
    if r.get("machine") not in STUDIO or r.get("seed") != 11:
        continue
    for k, (s, f) in M.items():
        if r["set"] == s:
            try:
                v[r["tag"]][k] = 100 * f(r)
            except (KeyError, TypeError):
                pass
start, ctrl, arms = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
def row(t):
    d = v.get(t, {})
    if len(d) < len(M):
        return None
    d = dict(d); d[MEAN] = sum(d[k] for k in NONSLIDE) / len(NONSLIDE)
    return d
cols = list(M) + [MEAN]
print("| ckpt | " + " | ".join(cols) + " |"); print("|---" * (len(cols) + 1) + "|")
s0 = row(start); print(f"| {start} (start) | " + " | ".join(f"{s0[c]:.1f}" for c in cols) + " |")
for it in range(100, 700, 100):
    cs = [row(f"{c}_{it}") for c in ctrl]
    cs = [c for c in cs if c]
    if cs:
        cm = {c: sum(x[c] for x in cs) / len(cs) for c in cols}
        print(f"| control mean {it} | " + " | ".join(f"{cm[c]:.1f}" for c in cols) + " |")
    for a in arms:
        d = row(f"{a}_{it}")
        if d and cs:
            print(f"| {a}_{it} (vs control) | " + " | ".join(f"{d[c]:.1f} ({d[c] - cm[c]:+.1f})" for c in cols) + " |")
