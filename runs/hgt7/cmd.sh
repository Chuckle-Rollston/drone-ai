#!/bin/bash
# hgt7 (25 Dec 2026, M1 Max): horizontal-gate probe like hgt6 (runs/hgt6/cmd.sh) but with hgt3's terms: vertical waypoint hg_wp 1.2,
# k_hg_align 15, braking ramp k_hg_speed 0.2 above 10 + 0.8 d within 12 m.
cd "$(dirname "$0")/../.."
ENVS=4096 OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1" exec bash runs/el/train_arm.sh hgt7 runs/el2c/ckpt_00600.pt 197 mps 0.05 0.9 0.05 0.05 0.05
