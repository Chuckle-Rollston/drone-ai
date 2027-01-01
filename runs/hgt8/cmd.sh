#!/bin/bash
# hgt8 (25 Dec 2026, M1 Pro): horizontal-gate probe like hgt6 but with larger quarter turns (hg_rise 2.4-3.0 m: feasible pass speed
# sqrt(3 g r) 8.4-9.4 m/s; the ceiling allows ~3 m), the easy end of a radius curriculum. 2048 envs, 4096 banks, sample_chunk 256.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_rise=2.4,3.0 sample_chunk=256" EXTRA_SET="hg_wp=3.0 hg_wp_angle=35 hg_wp_tol=1.0 hg_flat_fast=1 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1" exec bash runs/el/train_arm.sh hgt8 runs/el2c/ckpt_00600.pt 198 mps 0.05 0.9 0.05 0.05 0.05
