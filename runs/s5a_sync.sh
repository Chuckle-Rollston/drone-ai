#!/bin/bash
# s5a trains on the M1 Max (~/drone-ai-remote/student_mem). Copy the ablation rows and the run back every 20 min (no deletes);
# after TRAIN_DONE evaluate on the Studio as usual (after_se, knob_eval, knob_eval_last).
cd "$(dirname "$0")/.."
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/student_mem
mkdir -p runs/s5a
while true; do
  rsync -a $R:$RD/runs/s5a/ runs/s5a/ 2>/dev/null; rsync -a $R:$RD/runs/s5a_m1max.out runs/s5a_m1max.out 2>/dev/null
    grep -q "TRAIN_DONE\|FAILED\|INCOMPLETE" runs/s5a_m1max.out 2>/dev/null && break
  sleep 1200
done
sleep 30; rsync -a $R:$RD/runs/s5a/ runs/s5a/; rsync -a $R:$RD/runs/s5a_m1max.out runs/s5a_m1max.out
echo "synced $(date)"; grep -q TRAIN_DONE runs/s5a_m1max.out || { echo "remote run did not finish cleanly"; exit 1; }
bash runs/after_se.sh s5a 999999 > runs/s5a_after.out 2>&1
bash runs/knob_eval.sh s5a > runs/s5a_knob_eval.out 2>&1
bash runs/knob_eval_last.sh s5a >> runs/s5a_knob_eval.out 2>&1
echo "s5a evaluated $(date)"
