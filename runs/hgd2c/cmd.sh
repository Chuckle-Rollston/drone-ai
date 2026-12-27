#!/bin/bash
# hgd2c (25 Dec 2026, M1 Pro): consolidation of hgd2 500 as hgd1c (old_share 0.65, el2c element shares, hg 0.25 with hg_gates 0.6),
# hg_climb 0.3, normal gate heights, hgd2's braking terms with hg_start 0.1 (all before dives), mixdive imitation 0.02 -> 0 at 400,
# 5 % demonstration starts, calm and smooth terms. lr 1.5e-4 decaying from 100, std 0.12 -> 0.08; 2048 envs, 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.65 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.3 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=1.0" \
  EXTRA_ARGS="--demos runs/hgate_demos/mixdive --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgd2c runs/hgd2/ckpt_00500.pt 219 mps 0.2 0.25 0.2 0.2 0.1
