#!/bin/bash
# copies sf4a's checkpoints, metrics and log back from the M1 Max every 10 min; ends after the run's process is gone (final copy)
H=charles@Noahs-MacBook-Pro.local
D="$(cd "$(dirname "$0")" && pwd)"
R=${1:-sf4a}
while true; do
  rsync -aq --exclude src "$H:drone-ai-remote/safety/runs/$R/" "$D/../$R/remote/" 2>/dev/null
  if ! ssh -o ConnectTimeout=10 $H "pgrep -f 'train.py --name $R |runs/$R/after.sh' >/dev/null"; then
    sleep 5; rsync -aq --exclude src "$H:drone-ai-remote/safety/runs/$R/" "$D/../$R/remote/"; echo "$R finished $(date)"; exit 0
  fi
  sleep 600
done
