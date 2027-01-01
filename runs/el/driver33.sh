#!/bin/bash
# driver33 (26 Dec 2026), Studio + M1 Max: hgm5s (smoothing of hgm5 400, 200 iterations) on the M1 Max after hgu2c's training there ends;
# evaluates 100/200 (all sets), chatter; report_hgm5s.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals33
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver33.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals33/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals33.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals33.log 2>&1
  touch $D/evals33/${n}_$it.done; log "done $c"; }
F="movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin"
log "driver33 started (PID $$)"
while ssh $X "pgrep -f 'train.py --name hgu2c ' >/dev/null"; do sleep 60; done
log "M1 Max free (hgu2c training over)"
ssh $X "mkdir -p ~/$RD/runs/hgm5s"; rsync -aq runs/hgm5s/cmd.sh $X:$RD/runs/hgm5s/
ssh $X "cd ~/$RD && bash runs/hgm5s/cmd.sh > runs/hgm5s/train.log 2>&1" &
sp=$!; log "hgm5s started on the M1 Max"
while kill -0 $sp 2>/dev/null; do pull hgm5s; [ -f runs/hgm5s/ckpt_00100.pt ] && { sleep 10; ev hgm5s 100 "$F"; }; sleep 120; done
pull hgm5s; log "hgm5s finished: $(ls runs/hgm5s | grep -c ckpt_) checkpoints"
[ -f runs/hgm5s/ckpt_00200.pt ] || { log "hgm5s failed"; exit 1; }
ev hgm5s 100 "$F"; ev hgm5s 200 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgm5s/ckpt_00100.pt runs/hgm5s/ckpt_00200.pt --out results/elements/smoothness.jsonl >> $D/chatter33.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm4c hgm5 hgm5s --json $D/report_hgm5s.json --md $D/report_hgm5s.md >> $D/driver33.log 2>&1
touch $D/ALL_DONE_33; log "done"
