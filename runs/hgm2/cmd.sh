#!/bin/bash
# hgm2 (25 Dec 2026, M1 Max): moving elements with motion inputs for the actor (EnvCfg.actor_motion: gate and obstacle velocities;
# zero-initialised columns grafted onto hgm1s 200, so it starts as hgm1s). mgate_hard: sliding gates up to ~6 m/s are passed 57 % of
# the time (frame hits) by every teacher, which sees only positions. Shares: sliding 0.45 (0.6 of eligible gates), bobbing 0.35, moving
# 0.25, old_share 0.5; wider ranges as hgm1; k_smooth 0.6; critic warm-up 10; d05 imitation 0.02 -> 0 at 300; 4096 envs, 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.5 ITERS=400 DECAY=150 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=10 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,5.0" EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.6 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgm2 runs/hgm1s/ckpt_00200.pt 221 mps 0.15 0.2 0.35 0.45 0.25
