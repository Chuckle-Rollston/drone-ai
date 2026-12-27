#!/bin/bash
# driver47 (27 Dec 2026), Studio + M1 Pro: sf3d (continuation of sf3b 400, 300 iterations); waits for the M1 Pro lock (after sf3c).
# ckpt 200 / 300 swept on the Studio like the sf3 baseline.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
mkdir -p $D/evals47
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver47.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
sw() { local c=runs/$1/ckpt_00$2.pt; [ -f $D/evals47/$1_$2.done ] && return 0; log "sweeping $c"
  nice $PY -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals47.log 2>&1 && touch $D/evals47/$1_$2.done; log "done $c"; }
log "driver47 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/teachers ~/$RD/runs/sf3d"
rsync -aq runs/teachers/sf3b_00400.pt $P:$RD/runs/teachers/; rsync -aq runs/sf3d/cmd.sh $P:$RD/runs/sf3d/
for R in sf3d; do
  [ -f runs/$R/STOPPED ] && { log "$R skipped (STOPPED)"; continue; }
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
  log "$R started on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $R; [ -f runs/$R/ckpt_00200.pt ] && { sleep 10; sw $R 200; }; sleep 180; done
  pull $R; log "$R finished: $(ls runs/$R | grep -c ckpt_) checkpoints"
  if [ -f runs/$R/ckpt_00300.pt ]; then ( sw $R 200; sw $R 300; touch $D/DONE47_$R ) & else log "$R failed"; fi
done
wait; touch $D/ALL_DONE_47; log "done"
