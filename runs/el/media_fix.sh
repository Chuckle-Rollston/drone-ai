#!/bin/bash
# 25 Dec 2026: elem_media.py crashed on the movers set (cyl_v, fixed); render the missing sets into the same folders with a second
# index (clips_2.jsonl, README_2.md; the first part's clips are listed in README.md written here from the logs), then cp -n to main.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
PY=.venv/bin/python; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
while pgrep -f "elem_media.py --ckpt runs/el3a/ckpt_00800" >/dev/null; do sleep 30; done
for spec in "runs/el2a/ckpt_01000.pt media/elements_el2a_1000_20261225 runs/el/videos2.log runs/el/report_el2.md movers everything2" \
            "runs/el3a/ckpt_00800.pt media/elements_el3a_800_20261225 runs/el/videos3.log runs/el/report_el3.md movers hgate2 ldl"; do
  set -- $spec; C=$1; OUT=$2; LG=$3; REP=$4; shift 4
  [ -e $OUT/README.md ] || $PY - $C $OUT $LG <<'PY'
import ast, sys
c, out, lg = sys.argv[1:]
notes = [ast.literal_eval(l) for l in open(lg) if l.startswith("{'file'") and l.split("'")[3].split("_")[1] == out.split("_")[1]]
with open(f"{out}/README.md", "x") as fh:
    fh.write(f"# New-element teacher `{c}`, part 1\n\nOff-screen (Studio), seed 31, first 256 courses per set, route re-planned every 20 "
             "steps. The render stopped at the movers set (a script bug, fixed); the rest is in README_2.md / clips_2.jsonl.\n\n")
    for n in notes:
        fh.write(f"- `{n['file']}`: {n['set']} course {n['course']}, {'success' if n['success'] else 'failure'} ({n['gates']}/{n['of']} gates); "
                 f"set success on these courses {n['set_success_subset'] * 100:.1f} %" + (f" (base clip `{n['base_clip']}`)" if n.get('base_clip') else "") + "\n")
PY
  nice $PY -u scripts/elem_media.py --ckpt $C --base runs/el1a/ckpt_01200.pt --out $OUT --sets "$@" --index-suffix _2 --report $REP >> runs/el/videos_fix.log 2>&1
  mkdir -p $MAIN/$OUT; cp -n $OUT/* $MAIN/$OUT/ 2>/dev/null
  echo "$(date '+%d %H:%M') $OUT done" >> runs/el/videos_fix.log
done
