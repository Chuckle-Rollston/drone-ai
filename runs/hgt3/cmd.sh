#!/bin/bash
# hgt3 (25 Dec 2026, Studio): horizontal gates, from el2c 600 (the line's base). Warm-up starts hg_start 0.3 -> 0.1 over the run (8-15 m
# before the course's first horizontal gate on its approach line, 6-10 m/s); ramped braking k_hg_speed 0.2 above 10 + 0.8 d m/s within
# 12 m (3D) of a horizontal gate (always satisfiable; ends at 10 m/s: slanted passes are legal under the pass rule, so the cap is
# relaxed from the quarter-turn 8); full gate bonus on horizontal gates (hg_flat_fast); approach waypoint hg_wp 1.2 and k_hg_align 15.
# Horizontal gates on 0.25 of courses (hgt0-2: 0.5, which forgot ~7 points old_hard); old_share 0.5; 4096 envs, 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=4096 OLD=0.5 ITERS=500 DECAY=0 RESET=0.12 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1" exec bash runs/el/train_arm.sh hgt3 runs/el2c/ckpt_00600.pt 191 mps 0.2 0.25 0.2 0.2 0.1
