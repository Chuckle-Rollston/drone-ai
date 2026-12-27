#!/bin/bash
# driver11 (25 Dec 2026), Studio: consolidations of hgt7 500: hgt7c (M1 Max) and hgt7d (M1 Pro). Race-free copy as driver10.
# At 300/400/500: hgate2, everything2, ldl, old_hard + gen2 (the pass rule). At 500 also mgate, movers, hard, mloop, hairpin and
# hgate_warm_eval. report_consol.md against el2c 600. Releases the M1 Pro lock when hgt7d has ended.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals11
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver11.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { [ $1 = hgt7c ] && echo $X || echo $P; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals11/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = 500 ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals11.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals11.log 2>&1
  [ $it = 500 ] && nice $PY -u scripts/hgate_warm_eval.py $c >> $D/hgate_diag11.log 2>&1
  touch $D/evals11/${n}_$it.done; log "done $c"; }
log "driver11 started (PID $$)"
while true; do
  pull $X hgt7c; pull $P hgt7d; pend=0
  for n in hgt7c hgt7d; do
    for it in 300 400 500; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00500.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00500.pt ] && pend=1 || log "$n not running, no ckpt_00500"; fi
    fi
  done
  if [ ! -f $D/evals11/lock_released ] && ! alive hgt7d; then
    ssh $P 'cat ~/drone-ai-remote/.m1pro_lock/owner 2>/dev/null | grep -q hgt7d && rm -rf ~/drone-ai-remote/.m1pro_lock'; touch $D/evals11/lock_released; log "M1 Pro lock released"; fi
  [ $pend = 0 ] && break
  sleep 180
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt7 hgt7c hgt7d --json $D/report_consol.json --md $D/report_consol.md >> $D/driver11.log 2>&1
touch $D/ALL_DONE_11; log "done"
