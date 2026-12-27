#!/bin/bash
# s4z (--mem-grad) trains on the M1 Max (~/drone-ai-remote/student_mem). Copy the ablation rows and the run back every 20 min (no deletes);
# after TRAIN_DONE evaluate on the Studio as usual (after_se, knob_eval, knob_eval_last) plus the memory ablation at s=1 on the Studio:
# s4z last.pt, normal and --blank (s4o/s4t/s4w are done by s4w_sync.sh), sets two/long/gen2/everything2/level_nopole, seeds 11/12 -> results/student_el_mem.
cd "$(dirname "$0")/.."
until grep -q "s4w evaluated" runs/s4w_sync.log 2>/dev/null; do sleep 600; done   # Studio: one ablation at a time
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/student_mem
mkdir -p runs/s4z
while true; do
  rsync -a $R:$RD/runs/s4z/ runs/s4z/ 2>/dev/null; rsync -a $R:$RD/runs/s4z_m1max.out runs/s4z_m1max.out 2>/dev/null
    grep -q "TRAIN_DONE\|FAILED\|INCOMPLETE" runs/s4z_m1max.out 2>/dev/null && break
  sleep 1200
done
sleep 30; rsync -a $R:$RD/runs/s4z/ runs/s4z/; rsync -a $R:$RD/runs/s4z_m1max.out runs/s4z_m1max.out
echo "synced $(date)"; grep -q TRAIN_DONE runs/s4z_m1max.out || { echo "remote run did not finish cleanly"; exit 1; }
bash runs/after_se.sh s4z 999999 > runs/s4z_after.out 2>&1
bash runs/knob_eval.sh s4z > runs/s4z_knob_eval.out 2>&1
bash runs/knob_eval_last.sh s4z >> runs/s4z_knob_eval.out 2>&1
SETS=two,long,gen2,everything2,level_nopole
for ck in s4z:runs/s4z/last.pt; do
  for b in "" "--blank"; do
    nice -n 10 .venv/bin/python -u scripts/student_el_eval.py ${ck#*:} --suite full --safety 1 $b --only $SETS \
      --tag ${ck%%:*}-s100_last600 --out-dir results/student_el_mem
  done
done
echo "s4z evaluated $(date)"
