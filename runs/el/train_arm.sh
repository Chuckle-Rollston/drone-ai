#!/bin/bash
# New-element teachers (24 Dec 2026): fine-tune the hard-course teacher (hd1a 1200) on the hd1 course mix plus loop-de-loops,
# horizontal gates, bobbing blocks, sliding gates and more obstacles moving in plan, ramped in over ELEM_RAMP iterations
# (train.py --elem-ramp). Speed terms as hd1/fs3a; r_crash 30 and the success rule unchanged.
#   bash runs/el/train_arm.sh NAME BASE.pt SEED DEVICE [LDL HG VMOVE MG MOVE]
# Moving courses: live route (route_replan 20, as in every evaluation; cap 0.5 per step), no cross-track cost on legs with a moving
# obstacle or sliding gate (xt_moving_off), critic sees obstacle (incl. vertical) and gate velocities (priv_obst_vel, priv_gate_vel).
cd "$(dirname "$0")/../.."
NAME=$1; BASE=$2; SEED=$3; DEV=$4; LDL=${5:-0.3}; HG=${6:-0.25}; VM=${7:-0.3}; MG=${8:-0.3}; MV=${9:-0.15}
PY=${PY:-.venv/bin/python}
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
TR="gen=1 old_share=${OLD:-0.45} max_gates=32 pl3_room=1 split_room=1 mloop_room=1 hp_room=1 ldl_room=1 gates_hi=12 old_max_gates=15 gap_share=0.15 leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0.03 pl3_share=${PL3:-0.4} split_share=0.55 split_pl3=1 split_tries=8 dive_share=0.3 density_mix=0.05,0.1,0.3,0.55 mloop_share=${ML:-0.3} hp_share=${HP:-0.22} hp_tries=6 long_share=${LG:-0.35} ldl_share=$LDL hg_share=$HG vmove_share=$VM mg_share=$MG move_share=$MV ${EXTRA_TRACK:-}"
SET="lr_max=${LRMAX:-2e-4} gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75 xt_moving_off=1 mid_start=0.2 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20 route_obs=6 route_step=2.5 route_replan=20 route_replan_cap=0.5 bank_steps=${BANK_STEPS:-9600} bank_size=${BANK:-8192} priv_obst_vel=1 priv_gate_vel=1 pl3_shape=1 loop_shape=1 dive_shape=1 r_gate_fast=60 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=50 lap_ref=1.0 k_near=0.5 near_clear=0.3 ${EXTRA_SET:-}"
mkdir -p runs/$NAME
exec $CAF $PY -u scripts/train.py --name $NAME --resume $BASE --device $DEV --envs ${ENVS:-4096} --iters ${ITERS:-1200} --save-every 100 \
  --retry 0.5 --seed $SEED --long --obst-enc --start-difficulty 1.0 --up 0.6 --reset-std ${RESET:-0.15} --lr-decay-from ${DECAY:-800} --final-std ${FSTD:-0.08} \
  --lap-weight 0.5 --success-floor 0.5 --max-rss-gb ${RSS:-30} ${COMPILE---compile} --elem-ramp ${ELEM_RAMP:-400} ${RAMP_KEYS:+--elem-ramp-keys $RAMP_KEYS} --critic-warmup ${WARM:-20} ${EXTRA_ARGS:-} \
  --track $TR --phys latency_walk=0.004 latency_jitter=0.002 ${PHYS:-} --set $SET
