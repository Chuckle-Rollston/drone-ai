#!/bin/bash
# Does the path-length reward shorten the flown path? Fine-tunes START with and without it, equally long, two training seeds.
# START=ckpt.pt TAG=p1 ITERS=800 nohup scripts/after.sh PID scripts/path_runs.sh > runs/p1.log 2>&1 &
# START is copied when this script starts. Extra arguments go to train.py. Finished runs are skipped, so it can be started again.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/bin/python}; TAG=${TAG:-p1}; ITERS=${ITERS:-800}
mkdir -p runs results
[ -f runs/${TAG}_start.pt ] || cp "$START" runs/${TAG}_start.pt || exit 1
D=$($PY -c "import torch; c = torch.load('runs/${TAG}_start.pt', map_location='cpu', weights_only=False); print(round(c['difficulty'], 2))") || exit 1
echo "start $START at difficulty $D, $(date)"
EXTRA=("$@")
train() {  # name weight seed
    [ -f runs/$1/done ] && return
    rm -rf "runs/$1"; mkdir -p "runs/$1"
    echo "training $1, $(date)"
    $PY -u scripts/train.py --name $1 --long --iters $ITERS --resume runs/${TAG}_start.pt --start-difficulty $D --up 0.6 --critic-warmup 20 \
        --lr-decay-from $((ITERS / 4)) --final-std 0.1 --obst-enc --retry 0.5 --seed $3 "${EXTRA[@]}" \
        --set gamma=0.998 r_crash=30 k_view=0.15 k_path=$2 > runs/$1/train.log 2>&1 && touch runs/$1/done || echo "FAILED $1, see runs/$1/train.log"
}
compare() {  # output names: last checkpoints, trained equally long and not selected on anything
    o=$1; shift; c=(); for n in "$@"; do [ -f runs/$n/done ] && c+=(runs/$n/last.pt); done
    $PY scripts/compare_paths.py "${c[@]}" runs/${TAG}_start.pt --episodes ${EPISODES:-1000} --seed 21 22 --json results/$o.json > results/$o.txt 2>&1 || echo "FAILED comparison $o"
}
train ${TAG}_control_s0 0 0
train ${TAG}_path3_s0 3 0
compare ${TAG}_s0 ${TAG}_control_s0 ${TAG}_path3_s0
train ${TAG}_path1_s0 1 0
compare ${TAG}_s0 ${TAG}_control_s0 ${TAG}_path3_s0 ${TAG}_path1_s0
train ${TAG}_control_s1 0 1
train ${TAG}_path3_s1 3 1
compare ${TAG}_s1 ${TAG}_control_s1 ${TAG}_path3_s1
echo "all done, $(date)"
