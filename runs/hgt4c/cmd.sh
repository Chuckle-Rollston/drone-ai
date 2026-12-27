#!/bin/bash
# hgt4c (25 Dec 2026, Studio): consolidation of hgt4 400 (launched by driver8 only if hgt4 clearly improved horizontal gates):
# old_share 0.6, lr 1.5e-4 decaying from 100, std 0.12 -> 0.08, same horizontal-gate terms with hg_start 0.05, horizontal gates 0.2.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="hg_wp=3.0 hg_wp_angle=35 hg_wp_tol=1.0 hg_flat_fast=1 hg_start=0.05" \
  exec bash runs/el/train_arm.sh hgt4c runs/hgt4/ckpt_00400.pt 194 mps 0.2 0.2 0.2 0.2 0.1
