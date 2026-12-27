#!/bin/bash
# driver34 (26 Dec 2026), Studio + M1 Max: hgm5c (calm smoothing of hgm5 400, 300 iterations) on the M1 Max after hgu2c's training there ends;
# evaluates 100/200 (all sets), chatter; report_hgm5c.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals34
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver34.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals34/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals34.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals34.log 2>&1
  touch $D/evals34/${n}_$it.done; log "done $c"; }
F="movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin"
log "driver34 started (PID $$)"
while ssh $X "pgrep -f 'train.py --name ' >/dev/null"; do sleep 30; done
log "M1 Max free (hgu2c training over)"
ssh $X "mkdir -p ~/$RD/runs/hgm5c"; rsync -aq runs/hgm5c/cmd.sh $X:$RD/runs/hgm5c/
ssh $X "cd ~/$RD && bash runs/hgm5c/cmd.sh > runs/hgm5c/train.log 2>&1" &
sp=$!; log "hgm5c started on the M1 Max"
while kill -0 $sp 2>/dev/null; do pull hgm5c; [ -f runs/hgm5c/ckpt_00200.pt ] && { sleep 10; ev hgm5c 200 "$F"; }; sleep 120; done
pull hgm5c; log "hgm5c finished: $(ls runs/hgm5c | grep -c ckpt_) checkpoints"
[ -f runs/hgm5c/ckpt_00300.pt ] || { log "hgm5c failed"; exit 1; }
ev hgm5c 200 "$F"; ev hgm5c 300 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgm5c/ckpt_00200.pt runs/hgm5c/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter34.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm4c hgm5 hgm5c --json $D/report_hgm5c.json --md $D/report_hgm5c.md >> $D/driver34.log 2>&1
touch $D/ALL_DONE_34; log "done"
