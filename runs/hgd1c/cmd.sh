#!/bin/bash
# hgd1c (25 Dec 2026, M1 Pro): consolidation of hgd1 500, as hgc1d (old_share 0.65, el2c element shares, hg 0.25 with hg_gates 0.6),
# with hg_climb 0.35 to keep some dives, hg_start 0.1 (half of them before a diving gate), mixdive imitation 0.02 -> 0 at 400,
# 5 % demonstration starts, ct3b's calm and smooth terms. lr 1.5e-4 decaying from 100, std 0.12 -> 0.08; 2048 envs, 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.65 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--demos runs/hgate_demos/mixdive --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgd1c runs/hgd1/ckpt_00500.pt 214 mps 0.2 0.25 0.2 0.2 0.1
