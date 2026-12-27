#!/bin/bash
# hgc1d (25 Dec 2026, M1 Max): second consolidation arm of hgc1 500, beside hgc1c (M1 Pro, no imitation). hgc2 showed that imitating
# the scripted pilot is what carried hgc1's push (climb 42 % without it vs 80 %), so this arm keeps a little: d05 imitation 0.02 -> 0 at
# 400, 5 % demonstration starts. old_share 0.65, el2c element shares, hg_share 0.25 with hg_gates 0.6, ct3b's calm/smooth terms
# (k_smooth 0.4), hgt7's horizontal-gate terms (hg_start 0.1); lr 1.5e-4 decaying from 100, std 0.12 -> 0.08; 4096 envs, 500 iterations.
cd "$(dirname "$0")/../.."
OLD=0.65 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgc1d runs/hgc1/ckpt_00500.pt 211 mps 0.2 0.25 0.2 0.2 0.1
