#!/bin/bash
# driver16 (25 Dec 2026), Studio: hgc1c (M1 Pro, consolidation of hgc1 500). Evaluates 300/400/500, chatter at 500, releases the M1 Pro
# lock, report_calm4.md (hgt7e, hgc1, hgc1c, hgc2, ct3b against el2c 600).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals16
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver16.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { echo $P; }
last() { echo 500; }
its() { echo "300 400 500"; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals16/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = $(last $n) ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals16.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals16.log 2>&1
  touch $D/evals16/${n}_$it.done; log "done $c"; }
log "driver16 started (PID $$)"
while true; do
  pull $P hgc1c; pend=0
  for n in hgc1c; do L=$(last $n)
    for it in $(its $n); do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00$L.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00$L.pt ] && pend=1 || log "$n not running, no ckpt_00$L"; fi
    fi
  done
  if [ ! -f $D/evals16/lock_released ] && ! alive hgc1c; then
    ssh $P 'cat ~/drone-ai-remote/.m1pro_lock/owner 2>/dev/null | grep -q hgc1c && rm -rf ~/drone-ai-remote/.m1pro_lock'; touch $D/evals16/lock_released; log "M1 Pro lock released"; fi
  [ $pend = 0 ] && break
  sleep 180
done
nice $PY -u scripts/action_smoothness.py runs/hgc1c/ckpt_00500.pt --out results/elements/smoothness.jsonl >> $D/chatter16.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt7e hgc1 hgc1c hgc2 ctx/ct3b --json $D/report_calm4.json --md $D/report_calm4.md >> $D/driver16.log 2>&1
touch $D/ALL_DONE_16; log "done"
