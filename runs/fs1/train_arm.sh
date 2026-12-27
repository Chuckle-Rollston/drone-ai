#!/bin/bash
# fs1 phase 1 (overnight 23-24 Dec 2026): speed arms from the chain base, same course mix, 1200 iterations, save every 100.
#   bash runs/fs1/train_arm.sh NAME BASE.pt SEED DEVICE "ARM --set FIELDS"
# Mix (measured on 1024 CPU courses, scratch mix.py): plain 19.7 %, pl3 + split-S on the same course 20.3 %, pl3 only 26.0 %,
# split-S only 28.2 %, dive ~3-4 %, same-gate loop 3.0 %; 35.6 obstacles per course (density classes 5/15/30/50 %, 5+2 slots per leg);
# base courses 3-12 gates (max_gates 15 with pl3_room + split_room: the elements' gates always fit), 9.7 gates on average.
cd "$(dirname "$0")/../.."
NAME=$1; BASE=$2; SEED=$3; DEV=$4; ARM=$5
PY=${PY:-.venv/bin/python}
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
TR="gen=1 old_share=${OLD:-0.45} max_gates=15 pl3_room=1 split_room=1 gap_share=0.15 leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0.03 pl3_share=0.5 split_share=0.6 split_pl3=1 split_tries=8 dive_share=0.3 density_mix=0.05,0.15,0.3,0.5"
SET="lr_max=${LRMAX:-3e-4} gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75 mid_start=0.2 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20 route_obs=6 route_step=2.5 bank_steps=7200 priv_obst_vel=1 pl3_shape=1 loop_shape=1 dive_shape=1"
mkdir -p runs/$NAME
exec $CAF $PY -u scripts/train.py --name $NAME --resume $BASE --device $DEV --envs ${ENVS:-4096} --iters ${ITERS:-1200} --save-every 100 \
  --retry 0.5 --seed $SEED --long --obst-enc --start-difficulty 1.0 --up 0.6 --reset-std ${RESET:-0.2} --lr-decay-from ${DECAY:-900} --final-std ${FSTD:-0.12} \
  --lap-weight 0.5 --success-floor 0.6 --max-rss-gb 30 \
  --track $TR --phys latency_walk=0.004 latency_jitter=0.002 --set $SET $ARM
