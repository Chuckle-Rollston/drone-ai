#!/bin/bash
# hgt7d (25 Dec 2026, M1 Pro): second consolidation arm of hgt7 500, more conservative than hgt7c: old_share 0.7, hg_share 0.2,
# hg_gates 0.5; 2048 envs, 4096 banks, sample_chunk 256 (16 GB machine). Otherwise as hgt7c. 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.7 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.5 hg_max=3 sample_chunk=256" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  exec bash runs/el/train_arm.sh hgt7d runs/hgt7/ckpt_00500.pt 202 mps 0.2 0.2 0.2 0.2 0.1
