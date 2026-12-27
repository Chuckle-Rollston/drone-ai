#!/bin/bash
# Reward magnitudes of the fs3 arms on fs2a ckpt_00800 rollouts (1024 training-mix courses, seed 11) -> runs/fs3/reward_check.jsonl
cd "$(dirname "$0")/../.."
TR="gen=1 old_share=0.5 max_gates=15 pl3_room=1 split_room=1 gap_share=0.15 leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0.03 pl3_share=0.5 split_share=0.6 split_pl3=1 split_tries=8 dive_share=0.3 density_mix=0.05,0.15,0.3,0.5"
SET="gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75 route_obs=6 route_step=2.5 priv_obst_vel=1 pl3_shape=1 loop_shape=1 dive_shape=1"
A="r_gate_fast=60 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=50 lap_ref=1.0 k_near=0.5 near_clear=0.3"
B="r_gate_fast=120 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=150 lap_ref=1.0 r_crash=5 k_smooth=0.0015 k_rate=0"
for t in fs3a fs3b; do
  [ $t = fs3a ] && ARM=$A || ARM=$B
  nice .venv/bin/python scripts/fs3_reward_check.py runs/fs2a/ckpt_00800.pt --episodes 1024 --seed 11 --tag $t --json runs/fs3/reward_check.jsonl \
    --track $TR --phys latency_walk=0.004 latency_jitter=0.002 --set $SET $ARM
done
