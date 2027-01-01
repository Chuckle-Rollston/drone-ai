#!/bin/bash
# driver14 (25 Dec 2026), Studio: hgt7s (M1 Max, 300 iterations) and hgc1 (M1 Pro, 500). Copies back race-free; evaluates the full
# suite at hgt7s 200/300 and hgc1 300/500 (hgate2, everything2, ldl, old_hard + gen2; at the final checkpoint all element sets);
# writes the roll/pitch chatter (scripts/chatter.py if present) to chatter14.log; report_calm2.md against el2c 600; releases the M1 Pro lock.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals14
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver14.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { [ $1 = hgt7s ] && echo $X || echo $P; }
last() { [ $1 = hgt7s ] && echo 300 || echo 500; }
its() { [ $1 = hgt7s ] && echo "200 300" || echo "300 500"; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals14/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = $(last $n) ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals14.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals14.log 2>&1
  touch $D/evals14/${n}_$it.done; log "done $c"; }
log "driver14 started (PID $$)"
while true; do
  pull $X hgt7s; pull $P hgc1; pend=0
  for n in hgt7s hgc1; do L=$(last $n)
    for it in $(its $n); do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00$L.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00$L.pt ] && pend=1 || log "$n not running, no ckpt_00$L"; fi
    fi
  done
  if [ ! -f $D/evals14/lock_released ] && ! alive hgc1; then
    ssh $P 'cat ~/drone-ai-remote/.m1pro_lock/owner 2>/dev/null | grep -q hgc1 && rm -rf ~/drone-ai-remote/.m1pro_lock'; touch $D/evals14/lock_released; log "M1 Pro lock released"; fi
  [ $pend = 0 ] && break
  sleep 180
done
nice $PY -u scripts/action_smoothness.py runs/el2c/ckpt_00600.pt runs/hgt7e/ckpt_00400.pt runs/hgt7s/ckpt_00300.pt runs/hgc1/ckpt_00500.pt runs/ctx/ct3b/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter14.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt7e hgt7s hgc1 ctx/ct3b --json $D/report_calm2.json --md $D/report_calm2.md >> $D/driver14.log 2>&1
touch $D/ALL_DONE_14; log "done"
