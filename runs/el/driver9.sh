#!/bin/bash
# driver9 (25 Dec 2026), Studio: evaluates hgt5 (trained on the M1 Pro, copied back by m1pro_round.sh) like hgt4 in driver8: hgate2 +
# everything2 at 200, full + hgate_diag + hgate_warm_eval at 400; report_hgt5.md vs el2c 600 (with hgt4 rows when present).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals9
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver9.log; }
log "driver9 started (PID $$)"
while true; do
  c=runs/hgt5/ckpt_00200.pt
  if [ -f $c ] && [ ! -f $D/evals9/200.done ]; then sleep 20; log "evaluating $c"; nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 --seeds 11 12 --out $EV >> $D/evals9.log 2>&1; touch $D/evals9/200.done; log "done $c"; fi
  c=runs/hgt5/ckpt_00400.pt
  if [ -f $c ] && [ ! -f $D/evals9/400.done ]; then sleep 20; log "evaluating $c (full)"
    nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals9.log 2>&1
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_hgt5_ckpt_00400.json >> $D/evals9.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals9.log 2>&1
    nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag9.log 2>&1; nice $PY -u scripts/hgate_warm_eval.py $c >> $D/hgate_diag9.log 2>&1
    touch $D/evals9/400.done; log "done $c"; break; fi
  if [ -f $D/M1PRO_ROUND_DONE ] && [ ! -f runs/hgt5/ckpt_00400.pt ]; then log "hgt5 incomplete"; break; fi
  sleep 120
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt4 hgt5 --json $D/report_hgt5.json --md $D/report_hgt5.md >> $D/driver9.log 2>&1
touch $D/ALL_DONE_9; log "done"
