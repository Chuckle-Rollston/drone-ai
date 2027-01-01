#!/bin/bash
# driver53 (27 Dec 2026): sf3j (low-lr polish of sf3h 400) on the M1 Pro under the lock; sweep of ckpt 200 / 100 (s 0, 1) and the
# hgate climb-only diag (s 1 and 0, sf3b 400 baseline at s 0, seeds 11 / 12) for both, all on the M1 Pro, then the lock is released.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; R=sf3j
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver53.log; }
log "driver53 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/; ssh $P "mkdir -p ~/$RD/runs/$R"; rsync -aq runs/$R/cmd.sh $P:$RD/runs/$R/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$R elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; \
  ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/$R/cmd.sh > runs/$R/train.log 2>&1; \
  for c in runs/$R/ckpt_00200.pt runs/$R/ckpt_00100.pt; do [ -f \$c ] && caffeinate -is .venv/bin/python -u scripts/safety_sweep.py \$c --s 0 1 --sets $SETS --seeds 11 12 --out results/safety/sweep_sf3g_m1pro.jsonl >> runs/$R/sweep.log 2>&1; done; \
  touch runs/$R/SWEPT; \
  for k in 1.0 0.0; do for c in runs/$R/ckpt_00200.pt runs/$R/ckpt_00100.pt runs/teachers/sf3b_00400.pt; do for s in 11 12; do \
    [ \$k = 1.0 ] && [ \$c = runs/teachers/sf3b_00400.pt ] && continue; \
    [ -f \$c ] && caffeinate -is .venv/bin/python -u scripts/hgate_diag.py \$c --set hgate --seed \$s --safety \$k --out results/elements/hgate_diag_m1pro.jsonl > /dev/null 2>&1; done; done; done; \
  rm -rf ~/drone-ai-remote/.m1pro_lock; touch runs/$R/DIAG"
rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='*.log' --exclude='*' $P:$RD/runs/$R/ runs/$R/
rsync -aq $P:$RD/results/safety/sweep_sf3g_m1pro.jsonl results/safety/; rsync -aq $P:$RD/results/elements/hgate_diag_m1pro.jsonl results/elements/
touch $D/ALL_DONE_53; log "done"
