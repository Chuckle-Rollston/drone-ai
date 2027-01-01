#!/bin/bash
# Prints sf3j vs sf3b 400 / sf3h 400 (M1 Pro): climb-only diag at s 1 / 0 and the sweep pivot.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
python3 - <<'PY'
import json
for l in open('results/elements/hgate_diag_m1pro.jsonl'):
    d = json.loads(l)
    if not any(k in d['checkpoint'] for k in ('sf3b_00400', 'sf3h/ckpt_00400', 'sf3j')): continue
    c = d['course']
    print(d['checkpoint'], 's', d.get('safety'), 'seed', d['seed'], 'climb-only', c['success_climb_only'], 'climb gates', d['climbing_passed'], '/', d['climbing_reached'])
PY
python3 - <<'PY'
import json
rows = [l for l in open('results/safety/sweep_sf3g_m1pro.jsonl') if any(k in json.loads(l)['checkpoint'] for k in ('sf3b_00400', 'sf3h/ckpt_00400', 'sf3j'))]
open('/private/tmp/claude-501/s/573168333423/scratchpad/sf3j_rows.jsonl', 'w').writelines(rows)
PY
python3 runs/sf3/pivot.py /private/tmp/claude-501/s/573168333423/scratchpad/sf3j_rows.jsonl
