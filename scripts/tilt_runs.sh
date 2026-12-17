#!/bin/sh
# Teach tilted gates: fine-tune START (a long-course checkpoint) with a curriculum on the share of tilted gates, then compare
# with START on held-out seeds and film a tilted course.
# START=runs/t1_start.pt TAG=t1a ITERS=1500 nohup scripts/after_all.sh PID scripts/tilt_runs.sh > runs/t1a.queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/Users/charlesrollston/Desktop/Python.nosync/drone-ai/.venv/bin/python}; TAG=${TAG:-t1a}; ITERS=${ITERS:-1500}
START=${START:-runs/t1_start.pt}; EPISODES=${EPISODES:-1000}; DEVICE=${DEVICE:-mps}
mkdir -p runs/$TAG results media/tilted
echo "training $TAG from $START, $ITERS iterations, $(date)"
$PY -u scripts/train.py --name $TAG --long --iters $ITERS --resume $START --start-difficulty 1.0 --tilt ${TILT:-0.3} --tilt-start 0.05 \
    --up 0.6 --critic-warmup 10 --lr-decay-from $((ITERS * 2 / 3)) --final-std 0.1 --obst-enc --retry 0.5 --eval-every 100 --device $DEVICE "$@" \
    --set gamma=0.998 r_crash=30 k_view=0.15 r_timeout=30 > runs/$TAG/train.log 2>&1 || { echo "FAILED training, see runs/$TAG/train.log"; exit 1; }
echo "comparing, $(date)"
C="media/courses/chimney.json media/courses/dive.json media/courses/stairwell.json media/courses/loop.json"
$PY scripts/tilt_compare.py $START runs/$TAG/best.pt runs/$TAG/last.pt --episodes $EPISODES --device $DEVICE --courses $C \
    --json results/tilt_compare_$TAG.json > results/tilt_compare_$TAG.txt 2>&1 || echo "FAILED comparison"
[ "${REPLAY:-1}" = 1 ] && for c in loop chimney; do
    $PY scripts/replay.py runs/$TAG/best.pt --course media/courses/$c.json --episodes 50 --pick median --device $DEVICE --out media/tilted/${TAG}_$c > media/tilted/${TAG}_$c.txt 2>&1 || echo "FAILED replay $c"
done
echo "all done, $(date)"
