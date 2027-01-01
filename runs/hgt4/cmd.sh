#!/bin/bash
# hgt4 (25 Dec 2026, Studio): horizontal gates, from el2c 600. hgt1-3 never braked or pulled up (still ~16 m/s at 1.5 m even from 6-10 m/s
# warm-up starts: the policy speeds up again). The pass rule accepts slanted passes, and at an 11 deg climb a 0.1 m height error is
# 0.6 m along, so the near frame bar is hit; a steeper straight line is more forgiving. So: approach waypoint 3 m back on a 35 deg
# climb line through the opening (hg_wp_angle 35, accepted within 1 m), no braking ramp, no vertical-pass bonus, full gate bonus;
# warm-up starts 0.2 -> 0.05; more exploration (std 0.2); horizontal gates 0.25 of courses, old_share 0.5; 400 iterations.
cd "$(dirname "$0")/../.."
ENVS=4096 OLD=0.5 ITERS=400 DECAY=0 RESET=0.2 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="hg_wp=3.0 hg_wp_angle=35 hg_wp_tol=1.0 hg_flat_fast=1 hg_start=0.2" \
  EXTRA_ARGS="--hg-start-end 0.05" exec bash runs/el/train_arm.sh hgt4 runs/el2c/ckpt_00600.pt 193 mps 0.2 0.25 0.2 0.2 0.1
