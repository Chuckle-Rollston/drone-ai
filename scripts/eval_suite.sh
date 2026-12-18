#!/bin/bash
# Full comparison suite for one checkpoint: long courses (nominal randomisation, new randomisation, latency 35/50 ms),
# two-gate course, gap test courses. 2000 episodes, seeds 11 and 12.  scripts/eval_suite.sh CKPT TAG
set -e
CK=$1; TAG=$2; OUT=results/l1b; PY=${PY:-.venv/bin/python}
NEW="latency_walk=0.004 latency_jitter=0.002 tw_range=3,10"
mkdir -p $OUT
for S in 11 12; do
  $PY scripts/evaluate.py $CK --long --episodes 2000 --seed $S --json $OUT/${TAG}_long_s$S.json | head -3
  $PY scripts/evaluate.py $CK --long --episodes 2000 --seed $S --phys $NEW --json $OUT/${TAG}_long_newrand_s$S.json | head -3
  $PY scripts/evaluate.py $CK --long --episodes 2000 --seed $S --phys latency=0.035 latency_range=0.035,0.035 --json $OUT/${TAG}_long_lat35_s$S.json | head -3
  $PY scripts/evaluate.py $CK --long --episodes 2000 --seed $S --phys latency=0.05 latency_range=0.05,0.05 --json $OUT/${TAG}_long_lat50_s$S.json | head -3
  $PY scripts/evaluate.py $CK --episodes 2000 --seed $S --json $OUT/${TAG}_two_gate_s$S.json | head -3
  $PY scripts/gap_test.py $CK --episodes 2000 --seed $S --json $OUT/${TAG}_gaps_s$S.json
  $PY scripts/gap_test.py $CK --episodes 2000 --seed $S --phys $NEW --widths 1.2,2,3 --json $OUT/${TAG}_gaps_newrand_s$S.json
done
