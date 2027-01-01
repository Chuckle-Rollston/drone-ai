#!/bin/bash
# driver13 (25 Dec 2026), Studio: full element suite for the student agent's calm teachers ct1b / ct2a / ct3b (ckpt_00300, copied
# read-only from worktree student-el into runs/ctx/). Same sets and tools as the el2c 600 row: report_calm.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver13.log; }
log "driver13 started (PID $$)"
for r in ct1b ct2a ct3b; do c=runs/ctx/$r/ckpt_00300.pt
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets everything2 ldl mgate movers hard mloop hairpin hgate2 --seeds 11 12 --out $EV >> $D/evals13.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_ctx_${r}_ckpt_00300.json >> $D/evals13.log 2>&1
  log "done $c"
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs ctx/ct1b ctx/ct2a ctx/ct3b --json $D/report_calm.json --md $D/report_calm.md >> $D/driver13.log 2>&1
touch $D/ALL_DONE_13; log "done"
