#!/bin/bash
# driver52 (27 Dec 2026): sf3i (continuation of sf3h 400) on the M1 Pro under the lock, then its ckpt 300 / 200 swept there (same file as
# sf3b / sf3h M1 Pro rows); the hgate diag for those checkpoints follows via runs/sf3i/diag_m1pro.sh.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; R=sf3i
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver52.log; }
log "driver52 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/; ssh $P "mkdir -p ~/$RD/runs/$R"; rsync -aq runs/$R/cmd.sh $P:$RD/runs/$R/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; \
  ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; \
  for c in runs/$R/ckpt_00300.pt runs/$R/ckpt_00200.pt; do [ -f \$c ] && caffeinate -is .venv/bin/python -u scripts/safety_sweep.py \$c --s 0 1 --sets $SETS --seeds 11 12 --out results/safety/sweep_sf3g_m1pro.jsonl > runs/$R/sweep.log 2>&1; done; \
  rm -rf ~/drone-ai-remote/.m1pro_lock; touch runs/$R/SWEPT"
rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='*.log' --exclude='*' $P:$RD/runs/$R/ runs/$R/
rsync -aq $P:$RD/results/safety/sweep_sf3g_m1pro.jsonl results/safety/
touch $D/ALL_DONE_52; log "done"
