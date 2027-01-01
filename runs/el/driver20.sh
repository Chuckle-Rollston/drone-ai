#!/bin/bash
# driver20 (25 Dec 2026), Studio: hgs2 (M1 Max, second speed step from hgs1 400, 400 iterations). Evaluates 200/300/400 (full element
# sets at 400), chatter at 300 and 400, report_speed2.md (hgc1d, hgs1, hgs2 against el2c 600).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals20
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver20.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
host() { echo $X; }
last() { echo 400; }
its() { echo "200 300 400"; }
alive() { ssh -o ConnectTimeout=10 $(host $1) "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals20/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl $( [ $it = $(last $n) ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals20.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals20.log 2>&1
  touch $D/evals20/${n}_$it.done; log "done $c"; }
log "driver20 started (PID $$)"
while true; do
  pull $X hgs2; pend=0
  for n in hgs2; do L=$(last $n)
    for it in $(its $n); do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it; }; done
    if [ ! -f runs/$n/ckpt_00$L.pt ]; then
      if alive $n; then pend=1; else sleep 30; pull $(host $n) $n; [ -f runs/$n/ckpt_00$L.pt ] && pend=1 || log "$n not running, no ckpt_00$L"; fi
    fi
  done
  [ $pend = 0 ] && break
  sleep 180
done
nice $PY -u scripts/action_smoothness.py runs/hgs2/ckpt_00300.pt runs/hgs2/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter20.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgc1d hgs1 hgs2 --json $D/report_speed2.json --md $D/report_speed2.md >> $D/driver20.log 2>&1
touch $D/ALL_DONE_20; log "done"
