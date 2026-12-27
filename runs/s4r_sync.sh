#!/bin/bash
# s4r trains on the M1 Max (~/drone-ai-remote/student_wide). Every 20 min copy checkpoints, metrics and logs back to runs/s4r/ here
# (never deleting anything); when the remote run prints TRAIN_DONE (or FAILED/INCOMPLETE), copy everything, then evaluate on the
# Studio like every other run: after_se.sh (curve per checkpoint + full suite on best), knob_eval.sh and knob_eval_last.sh.
cd "$(dirname "$0")/.."
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/student_wide
mkdir -p runs/s4r
while true; do
  rsync -a $R:$RD/runs/s4r/ runs/s4r/ 2>/dev/null; rsync -a $R:$RD/runs/s4r.out runs/s4r.out 2>/dev/null
  grep -q "TRAIN_DONE\|FAILED\|INCOMPLETE" runs/s4r.out 2>/dev/null && break
  sleep 1200
done
sleep 30; rsync -a $R:$RD/runs/s4r/ runs/s4r/; rsync -a $R:$RD/runs/s4r.out runs/s4r.out
echo "synced $(date)"; cat runs/s4r.out
grep -q TRAIN_DONE runs/s4r.out || { echo "remote run did not finish cleanly"; exit 1; }
bash runs/after_se.sh s4r 999999 > runs/s4r_after.out 2>&1
bash runs/knob_eval.sh s4r > runs/s4r_knob_eval.out 2>&1
bash runs/knob_eval_last.sh s4r >> runs/s4r_knob_eval.out 2>&1
echo "s4r evaluated $(date)"
