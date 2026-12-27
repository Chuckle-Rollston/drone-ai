#!/bin/bash
# driver10 (25 Dec 2026), Studio: horizontal-gate probes hgt6 (Studio), hgt7 (M1 Max), hgt8 (M1 Pro), all from el2c 600. Copies the remote
# runs back on every pass (no race: a run counts as done only when its ckpt_00500 is here or it is gone and a final copy found nothing).
# Evaluates hgate2 + everything2 at 300 and 500, plus at 500 ldl, old_hard + gen2, hgate_diag, hgate_warm_eval; report_probe.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals10
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver10.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
alive() { case $1 in hgt6) pgrep -f "train.py --name hgt6 " >/dev/null;; hgt7) ssh -o ConnectTimeout=10 $X 'pgrep -f "train.py --name hgt7" >/dev/null';;
          hgt8) ssh -o ConnectTimeout=10 $P 'pgrep -f "train.py --name hgt8|runs/hgt8/cmd.sh" >/dev/null';; esac; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals10/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 $( [ $it = 500 ] && echo ldl ) --seeds 11 12 --out $EV >> $D/evals10.log 2>&1
  if [ $it = 500 ]; then
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00500.json >> $D/evals10.log 2>&1
    nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag10.log 2>&1; nice $PY -u scripts/hgate_warm_eval.py $c >> $D/hgate_diag10.log 2>&1
  fi
  touch $D/evals10/${n}_$it.done; log "done $c"; }
log "driver10 started (PID $$)"
while true; do
  pull $X hgt7; pull $P hgt8; pend=0
  for n in hgt6 hgt7 hgt8; do
    for it in 300 500; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00500.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $X hgt7; pull $P hgt8; [ -f runs/$n/ckpt_00500.pt ] && pend=1 || log "$n not running, no ckpt_00500"; fi
    fi
  done
  [ $pend = 0 ] && break
  sleep 120
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt6 hgt7 hgt8 --json $D/report_probe.json --md $D/report_probe.md >> $D/driver10.log 2>&1
touch $D/ALL_DONE_10; log "done"
