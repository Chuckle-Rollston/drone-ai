#!/bin/bash
# Student evaluations, all on the Studio (one machine), seeds 11/12:
#   bash runs/student_fast_plan/eval.sh CKPT [CKPT ...]
# fast set (1024 courses with a power loop AND a split-S, dense obstacles; scripts/fast_eval.py renders the camera for students),
# split set, pl3 set, and the s2f_compare suite (two-gate, long, gen-2, gaps). -> results/student_fast/*.jsonl
cd "$(dirname "$0")/../.."
P=.venv/bin/python
mkdir -p results/student_fast
for c in "$@"; do
  $P -u scripts/fast_eval.py $c --sets fast --seeds 11 12 --out results/student_fast/fast.jsonl
  $P -u scripts/split_eval.py $c --seeds 11 12 --out results/student_fast/split.jsonl
  $P -u scripts/pl3_eval.py $c --sets pl3 control family --seeds 11 12 --out results/student_fast/pl3.jsonl
done
$P -u scripts/s2f_compare.py "$@" --device mps --out results/student_fast/retention_$(date +%m%d_%H%M).json
