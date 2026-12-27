#!/bin/bash
# Hard-course teachers (24 Dec 2026): fine-tune a fast teacher on the fs course mix plus multi-loops, hairpins and 15-20-gate tracks,
# ramped in over the first HARD_RAMP iterations (train.py --hard-ramp). Speed terms as fs3a. r_crash 30 and the success rule unchanged.
#   bash runs/hard/train_arm.sh NAME BASE.pt SEED DEVICE [MLOOP HP LONG]
# Mix at the end of the ramp (1024 CPU courses, scratch mix.py, mloop 0.3 / hp 0.22 / long 0.2 => 14 / 16 / 12 %; long 0.35 => ~20 %):
# pl3 ~40 %, multi-loop ~14 %, split-S ~45 %, hairpin ~15 %, dive ~6 %, same-gate loop ~2 %, 15+ base gates ~20 %; no moving obstacles
# (the fs teachers observe the planned route, route_obs 6 / k_xt; AGENTS.md "Moving obstacles need a live route").
cd "$(dirname "$0")/../.."
NAME=$1; BASE=$2; SEED=$3; DEV=$4; ML=${5:-0.3}; HP=${6:-0.22}; LG=${7:-0.35}
PY=${PY:-.venv/bin/python}
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
TR="gen=1 old_share=${OLD:-0.45} max_gates=28 pl3_room=1 split_room=1 mloop_room=1 hp_room=1 gates_hi=12 old_max_gates=15 gap_share=0.15 leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0.03 pl3_share=0.4 split_share=0.55 split_pl3=1 split_tries=8 dive_share=0.3 density_mix=0.05,0.1,0.3,0.55 mloop_share=$ML hp_share=$HP hp_tries=6 long_share=$LG"
SET="lr_max=${LRMAX:-2e-4} gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75 mid_start=0.2 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20 route_obs=6 route_step=2.5 bank_steps=7200 priv_obst_vel=1 pl3_shape=1 loop_shape=1 dive_shape=1 r_gate_fast=60 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=50 lap_ref=1.0 k_near=0.5 near_clear=0.3 ${EXTRA_SET:-}"
mkdir -p runs/$NAME
exec $CAF $PY -u scripts/train.py --name $NAME --resume $BASE --device $DEV --envs ${ENVS:-4096} --iters ${ITERS:-1200} --save-every 100 \
  --retry 0.5 --seed $SEED --long --obst-enc --start-difficulty 1.0 --up 0.6 --reset-std ${RESET:-0.15} --lr-decay-from ${DECAY:-800} --final-std ${FSTD:-0.08} \
  --lap-weight 0.5 --success-floor 0.5 --max-rss-gb 30 --hard-ramp ${HARD_RAMP:-300} --critic-warmup ${WARM:-10} \
  --track $TR --phys latency_walk=0.004 latency_jitter=0.002 --set $SET
