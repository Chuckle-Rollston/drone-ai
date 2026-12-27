#!/bin/bash
# post_hgu2c (26 Dec 2026): after driver30, append "STUDENT TEACHER: runs/hgu2c/ckpt_00XXX.pt" to LOG.md for the better smooth hgu2c
# checkpoint (300 preferred: more training, best movers; else 200), if its report row passes the full rule and its chatter (level, max
# roll/pitch over seeds) is <= 0.03. The student queue watches for that exact text.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
until [ -f runs/el/ALL_DONE_30 ] || grep -q failed runs/el/driver30.log; do sleep 60; done
C=$(.venv/bin/python - <<'PY'
import json
ch = {}
for l in open("results/elements/smoothness.jsonl"):
    d = json.loads(l)
    if d.get("set") == "level":
        ch.setdefault(d["checkpoint"], []).append(max(d["dact"][1], d["dact"][2]))
rows = {l.split("`")[1]: l.rstrip().endswith("| yes |") for l in open("runs/el/report_hgu2.md") if l.startswith("| `runs/")}
for c in ("runs/hgu2c/ckpt_00300.pt", "runs/hgu2c/ckpt_00200.pt"):
    if rows.get(c) and c in ch and max(ch[c]) <= 0.03:
        print(c, max(ch[c])); break
PY
)
if [ -n "$C" ]; then
  set -- $C
  printf '\n## 26 Dec 2026 %s AEDT: hgu2c teacher for students (posted automatically by runs/el/post_hgu2c.sh)\n\n- STUDENT TEACHER: %s\n- Passes the full rule (runs/el/report_hgu2.md); chatter %s (level, roll/pitch max). Smooth all-rounder from hgd4c 400 with sliding-gate imitation; mgate_hard is its weak set (~15).\n' "$(date '+%H:%M')" "$1" "$2" >> LOG.md
  echo "posted $1 $2" > runs/el/post_hgu2c.done
else
  echo "no hgu2c checkpoint passes with chatter <= 0.03; nothing posted" > runs/el/post_hgu2c.done
fi
