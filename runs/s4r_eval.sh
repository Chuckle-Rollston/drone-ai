#!/bin/bash
# 27 Dec ~15:00: Studio resumed; s4r (M1 Max, GRU 512) already synced (TRAIN_DONE 14:47). Studio evaluation as for every run.
cd "$(dirname "$0")/.."
bash runs/after_se.sh s4r 999999 > runs/s4r_after.out 2>&1
bash runs/knob_eval.sh s4r > runs/s4r_knob_eval.out 2>&1
bash runs/knob_eval_last.sh s4r >> runs/s4r_knob_eval.out 2>&1
echo "s4r evaluated $(date)" >> runs/s4r_sync.log
