#!/bin/sh
# Teach tilted gates, power loops and tight spirals: fine-tune START (a long-course checkpoint) with a curriculum on the share of
# tilted gates (loops and spirals rise with it), then compare with START on held-out seeds and film the new courses.
# START=runs/t1_start.pt TAG=t1a ITERS=1500 nohup scripts/after_all.sh PID scripts/tilt_runs.sh > runs/t1a.queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/Users/charlesrollston/Desktop/Python.nosync/drone-ai/.venv/bin/python}; TAG=${TAG:-t1a}; ITERS=${ITERS:-1500}
START=${START:-runs/t1_start.pt}; EPISODES=${EPISODES:-1000}; DEVICE=${DEVICE:-mps}
mkdir -p runs/$TAG results media/tilted
echo "training $TAG from $START, $ITERS iterations, $(date)"
$PY -u scripts/train.py --name $TAG --long --iters $ITERS --resume $START --start-difficulty 1.0 --tilt ${TILT:-0.3} --tilt-start 0.05 \
    --loops ${LOOPS:-0.05} --spirals ${SPIRALS:-0.3} \
    --up 0.6 --critic-warmup 10 --lr-decay-from $((ITERS * 2 / 3)) --final-std 0.1 --obst-enc --retry 0.5 --eval-every 100 --device $DEVICE "$@" \
    --set gamma=0.998 r_crash=30 k_view=0.15 r_timeout=30 > runs/$TAG/train.log 2>&1 || { echo "FAILED training, see runs/$TAG/train.log"; exit 1; }
echo "comparing, $(date)"
C="chimney dive stairwell loop powerloop powerloop_side spiral_tight_up spiral_tight_down"
$PY scripts/tilt_compare.py $START runs/$TAG/best.pt runs/$TAG/last.pt --episodes $EPISODES --device $DEVICE \
    --loops ${LOOPS:-0.05} --spirals ${SPIRALS:-0.3} --courses $(for c in $C; do printf "media/courses/%s.json " $c; done) \
    --json results/tilt_compare_$TAG.json > results/tilt_compare_$TAG.txt 2>&1 || echo "FAILED comparison"
film() {   # film(course, out): the median success, or else a failure
    $PY scripts/replay.py runs/$TAG/best.pt --course media/courses/$1.json --episodes 50 --pick median --device $DEVICE --out $2 > $2.txt 2>&1 || echo "FAILED replay $1"
    [ -f $2.mp4 ] || $PY scripts/replay.py runs/$TAG/best.pt --course media/courses/$1.json --episodes 50 --pick fail --device $DEVICE --out ${2}_fail > ${2}_fail.txt 2>&1 || echo "FAILED replay $1 fail"
}
if [ "${REPLAY:-1}" = 1 ]; then
    for c in loop chimney; do film $c media/tilted/${TAG}_$c; done
    for c in powerloop powerloop_side spiral_tight_up; do film $c media/tilted/${c}_$TAG; done        # new names: never over older films
fi
echo "all done, $(date)"
