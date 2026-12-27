#!/bin/bash
# hgc1c (25 Dec 2026, M1 Pro): consolidation of hgc1 500 (ct3b + horizontal-gate push: climb 80.3 % but old_hard 76.4, gen2 59.4).
# hgt7c recipe (old_share 0.6, el2c element shares, hg_share 0.25 with hg_gates 0.6, lr 1.5e-4 decaying from 100, std 0.12 -> 0.08)
# with ct3b's calm and smooth terms (k_smooth 0.4) and hgt7's horizontal-gate terms (hg_start 0.1); no imitation (hgt7c had none).
# 2048 envs, 4096 banks, sample_chunk 256; 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.6 ITERS=500 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  exec bash runs/el/train_arm.sh hgc1c runs/hgc1/ckpt_00500.pt 210 mps 0.2 0.25 0.2 0.2 0.1
