#!/bin/bash
# hgt7c (25 Dec 2026, M1 Max): consolidation of hgt7 500 (climb 79 % but old_hard 77.8 / gen2 71.4 vs el2c 87.9 / 84.5).
# hgt3c recipe (old_share 0.6, lr 1.5e-4 decaying from 100, std 0.12 -> 0.08), other shares as el2c; horizontal gates kept denser
# than hgt3c (hg_share 0.25, hg_gates 0.6) so the new skill is rehearsed; hgt7's terms kept, hg_start constant 0.1. 500 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  exec bash runs/el/train_arm.sh hgt7c runs/hgt7/ckpt_00500.pt 201 mps 0.2 0.25 0.2 0.2 0.1
