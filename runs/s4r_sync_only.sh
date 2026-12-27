#!/bin/bash
# 27 Dec ~14:50: Studio paused by the owner. Copy s4r back from the M1 Max (no deletes) until it finishes; NO Studio evaluation.
# When the Studio is resumed, run: bash runs/after_se.sh s4r 999999; bash runs/knob_eval.sh s4r; bash runs/knob_eval_last.sh s4r
cd "$(dirname "$0")/.."
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/student_wide
while true; do
  rsync -a $R:$RD/runs/s4r/ runs/s4r/ 2>/dev/null; rsync -a $R:$RD/runs/s4r.out runs/s4r.out 2>/dev/null
  grep -q "TRAIN_DONE\|FAILED\|INCOMPLETE" runs/s4r.out 2>/dev/null && break
  sleep 600
done
sleep 30; rsync -a $R:$RD/runs/s4r/ runs/s4r/; rsync -a $R:$RD/runs/s4r.out runs/s4r.out
echo "s4r synced, Studio eval HELD $(date)"; tail -3 runs/s4r.out
