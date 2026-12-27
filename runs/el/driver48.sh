#!/bin/bash
# driver48 (27 Dec 2026), Studio + M1 Pro: sf3e (sf3b 400 + actor_motion graft, movers/vmove up, 400 iterations) on the M1 Pro under the lock;
# ckpt 300 / 400 swept on the Studio like the sf3 baseline (sf3b 400 rows already in results/safety/sweep_sf3_studio.jsonl).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
mkdir -p $D/evals48
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver48.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
sw() { local c=runs/$1/ckpt_00$2.pt; [ -f $D/evals48/$1_$2.done ] && return 0; log "sweeping $c"
  nice $PY -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals48.log 2>&1 && touch $D/evals48/$1_$2.done; log "done $c"; }
log "driver48 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/teachers ~/$RD/runs/sf3e"
rsync -aq runs/teachers/sf3b_00400.pt $P:$RD/runs/teachers/; rsync -aq runs/sf3e/cmd.sh $P:$RD/runs/sf3e/
for R in sf3e; do
  [ -f runs/$R/STOPPED ] && { log "$R skipped (STOPPED)"; continue; }
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
  log "$R started on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $R; [ -f runs/$R/ckpt_00300.pt ] && { sleep 10; sw $R 300; }; sleep 180; done
  pull $R; log "$R finished: $(ls runs/$R | grep -c ckpt_) checkpoints"
  if [ -f runs/$R/ckpt_00400.pt ]; then ( sw $R 300; sw $R 400; touch $D/DONE48_$R ) & else log "$R failed"; fi
done
wait; touch $D/ALL_DONE_48; log "done"
