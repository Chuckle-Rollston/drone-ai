#!/bin/bash
# s4w trains on the M1 Max (~/drone-ai-remote/student_mem). Copy the ablation rows and the run back every 20 min (no deletes);
# after TRAIN_DONE evaluate on the Studio as usual (after_se, knob_eval, knob_eval_last) plus the memory ablation at s=1 on the Studio:
# s4o, s4t and s4w last.pt, normal and --blank, sets two/long/gen2/everything2/level_nopole, seeds 11/12 -> results/student_el_mem.
cd "$(dirname "$0")/.."
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/student_mem
mkdir -p runs/s4w results/student_el_mem/m1max
while true; do
  rsync -a $R:$RD/runs/s4w/ runs/s4w/ 2>/dev/null; rsync -a $R:$RD/runs/mem_m1max.out runs/s4w_m1max.out 2>/dev/null
  rsync -a $R:$RD/results/student_el_mem/ results/student_el_mem/m1max/ 2>/dev/null
  grep -q "TRAIN_DONE\|FAILED\|INCOMPLETE" runs/s4w_m1max.out 2>/dev/null && break
  sleep 1200
done
sleep 30; rsync -a $R:$RD/runs/s4w/ runs/s4w/; rsync -a $R:$RD/runs/mem_m1max.out runs/s4w_m1max.out
echo "synced $(date)"; grep -q TRAIN_DONE runs/s4w_m1max.out || { echo "remote run did not finish cleanly"; exit 1; }
bash runs/after_se.sh s4w 999999 > runs/s4w_after.out 2>&1
bash runs/knob_eval.sh s4w > runs/s4w_knob_eval.out 2>&1
bash runs/knob_eval_last.sh s4w >> runs/s4w_knob_eval.out 2>&1
SETS=two,long,gen2,everything2,level_nopole
for ck in s4o:runs/start/s4o_last600.pt s4t:runs/s4t/last.pt s4w:runs/s4w/last.pt; do
  for b in "" "--blank"; do
    nice -n 10 .venv/bin/python -u scripts/student_el_eval.py ${ck#*:} --suite full --safety 1 $b --only $SETS \
      --tag ${ck%%:*}-s100_last600 --out-dir results/student_el_mem
  done
done
echo "s4w evaluated $(date)"
