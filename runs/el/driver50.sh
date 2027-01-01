#!/bin/bash
# driver50 (27 Dec 2026), Studio + M1 Pro: sf3g (self-imitation). On the M1 Pro under the lock: re-record sf3b 400's "different line"
# successes on the same 512 fresh layouts (record_self_demos --keep 16 --keep-cls line -> runs/self_demos/line), double the hard layouts'
# (runs/sf3g/weight.py -> line_w), train sf3g (runs/sf3g/cmd.sh). Then ckpt 300 / 400 swept on the Studio like the sf3 baseline.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; R=sf3g
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver50.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$R/ runs/$R/ 2>/dev/null; }
sw() { local c=runs/$R/ckpt_00$1.pt; [ -f $D/evals50/$1.done ] && return 0; log "sweeping $c"
  nice $PY -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals50.log 2>&1 && touch $D/evals50/$1.done; log "done $c"; }
mkdir -p $D/evals50; log "driver50 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/; ssh $P "mkdir -p ~/$RD/runs/sf3g"; rsync -aq runs/sf3g/cmd.sh runs/sf3g/weight.py $P:$RD/runs/sf3g/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'sf3g elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; \
  rm -rf runs/self_demos/line runs/self_demos/line_w; \
  caffeinate -is .venv/bin/python -u scripts/record_self_demos.py runs/teachers/sf3b_00400.pt --out runs/self_demos/line --layouts 512 --batch 64 --tries 16 --keep 16 --keep-cls line > runs/sf3g/record.log 2>&1 && \
  .venv/bin/python runs/sf3g/weight.py >> runs/sf3g/record.log 2>&1 && \
  ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/sf3g/cmd.sh > runs/sf3g/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "sf3g: recording then training on the M1 Pro"
while kill -0 $sp 2>/dev/null; do pull; [ -f runs/$R/ckpt_00300.pt ] && { sleep 10; sw 300; }; sleep 180; done
pull; rsync -aq $P:$RD/runs/sf3g/record.log runs/sf3g/ 2>/dev/null; log "sf3g ended: $(ls runs/$R | grep -c ckpt_) checkpoints; $(tail -1 runs/sf3g/record.log)"
if [ -f runs/$R/ckpt_00400.pt ]; then sw 300; sw 400; else log "sf3g failed"; fi
touch $D/ALL_DONE_50; log "done"
