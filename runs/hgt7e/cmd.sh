#!/bin/bash
# hgt7e (25 Dec 2026, M1 Max): second consolidation, from hgt7c 500 (old_hard 88.9 passes, gen2 81.9 is 0.6 under the bar;
# climb 72.8 %). old_share 0.7, lr 1e-4 decaying from 50, std 0.1 -> 0.08, hg_share 0.2 with hg_gates 0.6; 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.7 ITERS=400 DECAY=50 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  exec bash runs/el/train_arm.sh hgt7e runs/hgt7c/ckpt_00500.pt 203 mps 0.2 0.2 0.2 0.2 0.1
