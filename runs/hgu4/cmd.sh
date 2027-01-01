#!/bin/bash
# hgu4 (26 Dec 2026 16:30, M1 Max): gentle continuation of hgu2c 300 (everything2 68.7, chatter 0.023, mgate_hard 17). hgu3 pushed hard (sliding 0.6, period 1.5-3.5, imitation 0.04) and lost everything2 (62.6); here hgu2c's own recipe continues: sliding gates 0.4, period 1.5-4, imitation 0.02 -> 0 by 400, demo starts 0.05, old 0.65;
# lr 1e-4 decaying from 200, std -> 0.08; 400 iterations. Aim: mgate_hard up without losing everything2 or smoothness.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=400 DECAY=200 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.15 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.5 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgu4 runs/hgu2c/ckpt_00300.pt 245 mps 0.2 0.3 0.25 0.4 0.2
