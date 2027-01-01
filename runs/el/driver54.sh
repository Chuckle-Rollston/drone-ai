#!/bin/bash
# driver54 (28 Dec 2026): owner videos on the M1 Pro under the lock: sf3h 400 climbing horizontal-gate clips (scripts/hgate_climb_media.py)
# and sf3b 400 element successes at s=1 for the daily reel (scripts/elem_media.py --safety 1); media copied back to this worktree.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver54.log; }
log "driver54 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/; rsync -aq runs/teachers/sf3h_00400.pt $P:$RD/runs/teachers/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'owner videos elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; \
  SDL_VIDEODRIVER=dummy caffeinate -is .venv/bin/python -u scripts/hgate_climb_media.py --ckpt runs/teachers/sf3h_00400.pt --tag sf3h_400 \
    --base runs/teachers/sf3b_00400.pt --base-tag sf3b_400 --out media/hgate_climb_sf3h_400_20261228 > runs/el/media54_climb.log 2>&1; \
  SDL_VIDEODRIVER=dummy caffeinate -is .venv/bin/python -u scripts/elem_media.py --ckpt runs/teachers/sf3b_00400.pt --tag sf3b_400 --safety 1 \
    --sets ldl mloop hairpin mgate movers --successes 1 --no-failures --out media/sf3b_400_elements_20261228 > runs/el/media54_elem.log 2>&1; \
  rm -rf ~/drone-ai-remote/.m1pro_lock"
mkdir -p media
rsync -aq --ignore-existing $P:$RD/media/hgate_climb_sf3h_400_20261228 $P:$RD/media/sf3b_400_elements_20261228 media/
rsync -aq $P:$RD/runs/el/media54_climb.log $P:$RD/runs/el/media54_elem.log $D/
touch $D/ALL_DONE_54; log "done"
