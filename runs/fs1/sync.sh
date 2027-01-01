#!/bin/bash
# Copies the fs runs back every 5 min: pod (fs1c/d/e, later phase 2) and M1 Max (fs1b, ...) into tilt2/runs/<name>/.
# Runs until runs/fs1/STOP_SYNC exists. Logs to runs/fs1/sync.log.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
PS="ssh -o BatchMode=yes -o ConnectTimeout=15 -p 24583"; PH=root@195.26.233.15
MH=charles@Noahs-MacBook-Pro.local
while [ ! -f runs/fs1/STOP_SYNC ]; do
  for n in $(cat runs/fs1/pod_runs 2>/dev/null); do
    rsync -az --no-owner --no-group --exclude src -e "$PS" $PH:/workspace/drone-ai/runs/$n runs/ 2>/dev/null
    rsync -az -e "$PS" $PH:/workspace/drone-ai/runs/$n.log runs/$n/pod_train.log 2>/dev/null
  done
  rsync -az -e "$PS" $PH:/workspace/drone-ai/runs/ALL_DONE runs/fs1/POD_ALL_DONE 2>/dev/null
  for n in $(cat runs/fs1/m1max_runs 2>/dev/null); do
    rsync -az --exclude src $MH:drone-ai-remote/fast/runs/$n runs/ 2>/dev/null
  done
  echo "$(date +%H:%M) $(for n in $(cat runs/fs1/pod_runs runs/fs1/m1max_runs 2>/dev/null) fs1a; do echo -n "$n:$(cat runs/$n/pod_train.log runs/$n.log 2>/dev/null | grep -h '^it ' | tail -1 | cut -d' ' -f2) "; done)" >> runs/fs1/sync.log
  sleep 300
done
