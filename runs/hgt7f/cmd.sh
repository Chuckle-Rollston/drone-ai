#!/bin/bash
# hgt7f (25 Dec 2026, M1 Pro): second consolidation arm, from hgt7c 500. Keeps old_share 0.6 but halves the other element shares
# (ldl/vmove/mg 0.1, pl3 0.2, mloop 0.08, hairpin 0.06), so plain generator-2 courses are more common; hg_share 0.2, hg_gates 0.6.
# lr 1e-4 decaying from 50, std 0.1 -> 0.08; 2048 envs, sample_chunk 256; 400 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.6 ITERS=400 DECAY=50 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.08 HP=0.06 LG=0.2 PL3=0.2 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 sample_chunk=256" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  exec bash runs/el/train_arm.sh hgt7f runs/hgt7c/ckpt_00500.pt 204 mps 0.1 0.2 0.1 0.1 0.1
