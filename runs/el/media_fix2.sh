#!/bin/bash
# Replaces media_fix.sh (stopped 03:45 to move renders to the M1 Pro): el2a's missing sets finish on the Studio (PID 58537, already on
# its last set), then cp -n; el3a 800's missing sets (movers, hgate2, ldl) render on the M1 Pro.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai; E3=media/elements_el3a_800_20261225
[ -e $E3/README.md ] || .venv/bin/python - <<'PY'
import ast
out = "media/elements_el3a_800_20261225"
notes = [ast.literal_eval(l) for l in open("runs/el/videos3.log") if l.startswith("{'file'")]
with open(f"{out}/README.md", "x") as fh:
    fh.write("# New-element teacher `runs/el3a/ckpt_00800.pt`, part 1\n\nOff-screen (Studio), seed 31, first 256 courses per set, route "
             "re-planned every 20 steps. The render stopped at the movers set (a script bug, fixed); movers / hgate2 / ldl were rendered on "
             "the M1 Pro: README_2.md / clips_2.jsonl.\n\n")
    for n in notes:
        fh.write(f"- `{n['file']}`: {n['set']} course {n['course']}, {'success' if n['success'] else 'failure'} ({n['gates']}/{n['of']} gates); "
                 f"set success on these courses {n['set_success_subset'] * 100:.1f} %" + (f" (base clip `{n['base_clip']}`)" if n.get('base_clip') else "") + "\n")
PY
mkdir -p $MAIN/$E3; cp -n $E3/* $MAIN/$E3/
bash runs/el/m1pro_media.sh runs/el3a/ckpt_00800.pt $E3 runs/el1a/ckpt_01200.pt runs/el/report_el3.md _2 movers hgate2 ldl
while kill -0 58537 2>/dev/null; do sleep 60; done
E2=media/elements_el2a_1000_20261225; mkdir -p $MAIN/$E2; cp -n $E2/* $MAIN/$E2/
echo "$(date '+%d %H:%M') media_fix2 done" >> runs/el/m1pro_media.log
