#!/bin/bash
# driver29 (26 Dec 2026), Studio + M1 Max: hgm5 (continuation of hgm4c 300, 400 iterations) on the M1 Max; evaluates 200/400 (full sets at
# 400), chatter; report_mgate5.md + mgate_rates5.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals29
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver29.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals29/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals29.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals29.log 2>&1
  touch $D/evals29/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
log "driver29 started (PID $$)"
ssh $X "mkdir -p ~/$RD/runs/hgm5"; rsync -aq runs/hgm5/cmd.sh $X:$RD/runs/hgm5/
ssh $X "cd ~/$RD && test -f runs/hgm4c/ckpt_00300.pt && bash runs/hgm5/cmd.sh > runs/hgm5/train.log 2>&1" &
sp=$!; log "hgm5 started on the M1 Max"
while kill -0 $sp 2>/dev/null; do pull hgm5; [ -f runs/hgm5/ckpt_00200.pt ] && { sleep 10; ev hgm5 200 "$S"; }; sleep 180; done
pull hgm5; log "hgm5 finished: $(ls runs/hgm5 | grep -c ckpt_) checkpoints"
[ -f runs/hgm5/ckpt_00400.pt ] || { log "hgm5 failed"; exit 1; }
ev hgm5 200 "$S"; ev hgm5 400 "$S hard mloop hairpin"
nice $PY -u scripts/action_smoothness.py runs/hgm5/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter29.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm3 hgm4c hgm5 --json $D/report_mgate5.json --md $D/report_mgate5.md >> $D/driver29.log 2>&1
touch $D/ALL_DONE_29; log "done"
