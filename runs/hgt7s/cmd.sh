#!/bin/bash
# hgt7s (25 Dec 2026, M1 Max): hgt7e 400 (passes the full rule) made calm and smooth with ct3b's terms (student agent: speed rewards
# off, wider obstacle margin, k_view 0.3, k_smooth 0.4, k_rate 0.001), keeping hgt7's horizontal-gate terms (hg_start 0.1). el2c
# element shares, hg_share 0.2 with hg_gates 0.6, old_share 0.6. Horizontal gates held by imitation of the d05 pilot flights (0.05 -> 0
# at 300) plus 5 % demonstration starts. Critic warm-up 20 (rewards change), lr 1.5e-4 decaying from 50; 300 iterations as ct1b/ct3b.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=300 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=20 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.05 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgt7s runs/hgt7e/ckpt_00400.pt 207 mps 0.2 0.2 0.2 0.2 0.1
