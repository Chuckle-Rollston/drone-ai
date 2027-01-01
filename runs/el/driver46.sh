#!/bin/bash
# driver46 (27 Dec 2026), Studio + M1 Pro: sf3c (sf3a shares at sf1c's lr 1.5e-4, 600 iterations) on the M1 Pro; it waits for the lock, i.e. for
# sf3b to finish. ckpt 500 / 600 swept on the Studio like the sf3 baseline.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
mkdir -p $D/evals46
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver46.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
sw() { local c=runs/$1/ckpt_00$2.pt; [ -f $D/evals46/$1_$2.done ] && return 0; log "sweeping $c"
  nice $PY -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals46.log 2>&1 && touch $D/evals46/$1_$2.done; log "done $c"; }
log "driver46 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/teachers ~/$RD/runs/sf3c"
rsync -aq runs/teachers/sf1c_00600.pt $P:$RD/runs/teachers/; rsync -aq runs/sf3c/cmd.sh $P:$RD/runs/sf3c/
for R in sf3c; do
  [ -f runs/$R/STOPPED ] && { log "$R skipped (STOPPED)"; continue; }
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
  log "$R started on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $R; [ -f runs/$R/ckpt_00500.pt ] && { sleep 10; sw $R 500; }; sleep 180; done
  pull $R; log "$R finished: $(ls runs/$R | grep -c ckpt_) checkpoints"
  if [ -f runs/$R/ckpt_00600.pt ]; then ( sw $R 500; sw $R 600; touch $D/DONE46_$R ) & else log "$R failed"; fi
done
wait; touch $D/ALL_DONE_46; log "done"
