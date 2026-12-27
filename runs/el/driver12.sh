#!/bin/bash
# driver12 (25 Dec 2026), Studio: second consolidations from hgt7c 500: hgt7e (M1 Max), hgt7f (M1 Pro), 400 iterations each.
# Evaluates at 200/300/400 as driver11 (full element sets at 400); report_consol2.md against el2c 600; releases the M1 Pro lock.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals12
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver12.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { [ $1 = hgt7e ] && echo $X || echo $P; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals12/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = 400 ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals12.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals12.log 2>&1
  [ $it = 400 ] && nice $PY -u scripts/hgate_warm_eval.py $c >> $D/hgate_diag12.log 2>&1
  touch $D/evals12/${n}_$it.done; log "done $c"; }
log "driver12 started (PID $$)"
while true; do
  pull $X hgt7e; pull $P hgt7f; pend=0
  for n in hgt7e hgt7f; do
    for it in 200 300 400; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00400.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00400.pt ] && pend=1 || log "$n not running, no ckpt_00400"; fi
    fi
  done
  if [ ! -f $D/evals12/lock_released ] && ! alive hgt7f; then
    ssh $P 'cat ~/drone-ai-remote/.m1pro_lock/owner 2>/dev/null | grep -q hgt7f && rm -rf ~/drone-ai-remote/.m1pro_lock'; touch $D/evals12/lock_released; log "M1 Pro lock released"; fi
  [ $pend = 0 ] && break
  sleep 180
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt7c hgt7e hgt7f --json $D/report_consol2.json --md $D/report_consol2.md >> $D/driver12.log 2>&1
touch $D/ALL_DONE_12; log "done"
