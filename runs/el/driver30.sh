#!/bin/bash
# driver30 (26 Dec 2026), Studio + M1 Max: hgu2 (400) then hgu2c (300) on the M1 Max after hgm5's training there ends. Evaluates hgu2
# 200/400 and hgu2c 200/300 on the Studio (all sets at the last three: movers sets, mgate sets, hgate2, everything2, ldl, hard, mloop,
# hairpin, hgdive), chatter; report_hgu2.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals30
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver30.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals30/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals30.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals30.log 2>&1
  touch $D/evals30/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
F="$S hard mloop hairpin hgdive"
run_remote() { local n=$1 L=$2
  ssh $X "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $X:$RD/runs/$n/
  ssh $X "cd ~/$RD && bash runs/$n/cmd.sh > runs/$n/train.log 2>&1" &
  local sp=$!; log "$n started on the M1 Max"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it "$S"; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver30 started (PID $$)"
ssh $X "mkdir -p ~/$RD/runs/hgd4c"; rsync -aq runs/hgd4c/ckpt_00400.pt $X:$RD/runs/hgd4c/
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/
sleep 120
while ssh $X "pgrep -f 'train.py --name hgm5 ' >/dev/null"; do sleep 120; done
log "M1 Max free (hgm5 training over)"
run_remote hgu2 400 "200" || { log "hgu2 failed"; exit 1; }
ev hgu2 200 "$S"; ev hgu2 400 "$F"
run_remote hgu2c 300 "200" || { log "hgu2c failed"; exit 1; }
ev hgu2c 200 "$F"; ev hgu2c 300 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgu2/ckpt_00400.pt runs/hgu2c/ckpt_00200.pt runs/hgu2c/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter30.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgd4c hgm4c hgu2 hgu2c --json $D/report_hgu2.json --md $D/report_hgu2.md >> $D/driver30.log 2>&1
touch $D/ALL_DONE_30; log "done"
