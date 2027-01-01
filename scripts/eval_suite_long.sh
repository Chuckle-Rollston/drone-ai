#!/bin/bash
# usage: evalsuite.sh CHECKPOINT TAG   (from the worktree)
PY=../../../.venv/bin/python; CK=$1; T=$2; O=results/shortest_path
for s in 11 12; do
  $PY scripts/gap_usage.py $CK --episodes 2000 --seed $s --json $O/${T}_long_s$s.json > /dev/null
  $PY scripts/gap_test.py $CK --episodes 2000 --seed $s --json $O/${T}_gaps_s$s.json
  $PY scripts/evaluate.py $CK --episodes 2000 --seed $s --json $O/${T}_twogate_s$s.json > /dev/null 2>&1 || echo "two-gate: not applicable"
done
$PY scripts/gap_usage.py $CK --episodes 1000 --seed 13 --gates 24 --json $O/${T}_g24_s13.json > /dev/null
echo done $T
