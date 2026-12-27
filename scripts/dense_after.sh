#!/bin/bash
# After l1u: evaluations (dense and normal random hard courses, 2000 episodes, seed 11) of l1u best, its start (l1t best) and
# teacher_long, then media/dense_obstacles from l1u best. usage: scripts/dense_after.sh PID (from the worktree)
cd "$(dirname "$0")/.."
while ps -p $1 >/dev/null; do sleep 60; done
PY=../../../.venv/bin/python; O=results/dense
for pair in "l1u runs/l1u/best.pt" "l1t runs/l1t/best.pt" "teacher_long checkpoints/teacher_long.pt"; do
  set -- $pair
  $PY scripts/gap_usage.py $2 --episodes 2000 --seed 11 --track leg_cyl=5 leg_box=2 --json $O/$1_dense_s11.json > /dev/null 2>$O/$1_dense_s11.err
  $PY scripts/gap_usage.py $2 --episodes 2000 --seed 11 --json $O/$1_normal_s11.json > /dev/null 2>$O/$1_normal_s11.err
done
$PY scripts/gap_test.py runs/l1u/best.pt --episodes 2000 --seed 11 --json $O/l1u_gaps_s11.json > $O/l1u_gaps_s11.txt 2>&1
$PY scripts/dense_media.py runs/l1u/best.pt --out media/dense_obstacles --courses 256 --gates 8 --best 4 > $O/media.log 2>&1
echo done
