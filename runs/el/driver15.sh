#!/bin/bash
# driver15 (25 Dec 2026), Studio: hgc2 (M1 Max, 500 iterations; hgc1 without imitation). Evaluates 300/500 as driver14, chatter at 500,
# report_calm3.md (hgt7e, hgt7s, hgc1, hgc2, ct3b against el2c 600).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals15
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver15.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { echo $X; }
last() { echo 500; }
its() { echo "300 500"; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals15/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = $(last $n) ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals15.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals15.log 2>&1
  touch $D/evals15/${n}_$it.done; log "done $c"; }
log "driver15 started (PID $$)"
while true; do
  pull $X hgc2; pend=0
  for n in hgc2; do L=$(last $n)
    for it in $(its $n); do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00$L.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00$L.pt ] && pend=1 || log "$n not running, no ckpt_00$L"; fi
    fi
  done
  [ $pend = 0 ] && break
  sleep 180
done
nice $PY -u scripts/action_smoothness.py runs/hgc2/ckpt_00500.pt --out results/elements/smoothness.jsonl >> $D/chatter15.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt7e hgt7s hgc1 hgc2 ctx/ct3b --json $D/report_calm3.json --md $D/report_calm3.md >> $D/driver15.log 2>&1
touch $D/ALL_DONE_15; log "done"
