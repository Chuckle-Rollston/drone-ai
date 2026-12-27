#!/bin/bash
# hgt2 driver (25 Dec 2026), Studio: copies hgt2 back from the M1 Max and evaluates it like hgt0/hgt1 (driver4): hgate2 + everything2
# at 100/200, plus ldl, old_hard + gen2 and hgate_diag at 300; then report_hgt.md over hgt0/hgt1/hgt2 vs el2a 1000.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals5 runs/hgt2
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver5.log; }
sync() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $R:$RD/runs/hgt2/ runs/hgt2/ 2>/dev/null; }
rrun() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name hgt2" >/dev/null' 2>/dev/null; }
log "driver5 started (PID $$)"
sleep 120
while true; do
  rrun; r=$?; sync; pend=0
  for it in 100 200 300; do
    c=runs/hgt2/ckpt_$(printf %05d $it).pt; tag=hgt2_$it
    [ -f $D/evals5/$tag.done ] && continue
    if [ -f $c ]; then
      log "evaluating $c"
      if [ $it = 300 ]; then
        nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl --seeds 11 12 --out $EV >> $D/evals5.log 2>&1
        nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_hgt2_ckpt_00300.json >> $D/evals5.log 2>&1
        nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag5.log 2>&1
      else
        nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 --seeds 11 12 --out $EV >> $D/evals5.log 2>&1
      fi
      touch $D/evals5/$tag.done; log "done $c"
    else pend=1; fi
  done
  [ $pend = 0 ] && break
  [ $r != 0 ] && { sleep 60; sync; [ -f runs/hgt2/ckpt_00300.pt ] || { log "hgt2 not running and incomplete"; exit 1; }; }
  sleep 120
done
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el2a/ckpt_01000.pt --runs hgt0 hgt1 hgt2 --json $D/report_hgt.json --md $D/report_hgt.md >> $D/driver5.log 2>&1
touch $D/ALL_DONE_hgt2; log "done"
