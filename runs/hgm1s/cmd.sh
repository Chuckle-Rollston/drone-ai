#!/bin/bash
# hgm1s (25 Dec 2026, M1 Max): smoothing of hgm1c 400 (full rule passed, everything2 64.6, but roll/pitch chatter 0.053 / 0.051 on level
# courses, over the ~0.05 limit). Same mix and wider motion ranges as hgm1c, k_smooth 0.6 (was 0.4), lr 1e-4 decaying from 50, std
# 0.10 -> 0.08, d05 imitation 0.02 -> 0 at 200; 4096 envs, 200 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=200 DECAY=50 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.5 mg_travel=0.5,3.0 mg_period=1.5,5.0" EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.6 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 200 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgm1s runs/hgm1c/ckpt_00400.pt 220 mps 0.2 0.25 0.3 0.3 0.15
