#!/bin/bash
# driver45 (27 Dec 2026), Studio + M1 Pro only (the M1 Max belongs to the safety agent): sf3a then sf3b (knob fine-tunes from sf1c 600) on the
# M1 Pro under its lock, one after the other. Each run's ckpt 300 / 400 is swept on the Studio with safety_sweep at s = 0 and 1 on the same
# sets as the sf1c 600 Studio baseline (results/safety/sweep_sf3_studio.jsonl).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
mkdir -p $D/evals45
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver45.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
sw() { local c=runs/$1/ckpt_00$2.pt; [ -f $D/evals45/$1_$2.done ] && return 0; log "sweeping $c"
  nice $PY -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals45.log 2>&1 && touch $D/evals45/$1_$2.done; log "done $c"; }
log "driver45 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/teachers ~/$RD/runs/sf3a ~/$RD/runs/sf3b"
rsync -aq runs/teachers/sf1c_00600.pt $P:$RD/runs/teachers/; rsync -aq runs/sf3a/cmd.sh $P:$RD/runs/sf3a/; rsync -aq runs/sf3b/cmd.sh $P:$RD/runs/sf3b/
for R in sf3a sf3b; do
  [ -f runs/$R/STOPPED ] && { log "$R skipped (STOPPED)"; continue; }
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
  log "$R started on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $R; [ -f runs/$R/ckpt_00300.pt ] && { sleep 10; sw $R 300; }; sleep 180; done
  pull $R; log "$R finished: $(ls runs/$R | grep -c ckpt_) checkpoints"
  if [ -f runs/$R/ckpt_00400.pt ]; then ( sw $R 300; sw $R 400; touch $D/DONE45_$R ) & else log "$R failed"; fi
done
wait; touch $D/ALL_DONE_45; log "done"
