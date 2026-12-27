#!/bin/bash
# hgc1 (25 Dec 2026, M1 Pro): hgt7's horizontal-gate push (old_share 0.1, hg_share 0.9, hg_gates 0.6, hg_start 0.3 -> 0.1) on the
# student agent's calm, smooth teacher ct3b 300 (copied read-only to runs/ctx/ct3b), with ct3b's terms kept, plus imitation of the
# d05 pilot flights (0.05 -> 0 at 500) and 10 % demonstration starts. 2048 envs, 4096 banks, sample_chunk 256; 500 iterations.
# Needs a consolidation afterwards (as hgt7 -> hgt7c -> hgt7e).
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1 --demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.1 --bc-coef 0.05 --bc-iters 500 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgc1 runs/ctx/ct3b/ckpt_00300.pt 208 mps 0.05 0.9 0.05 0.05 0.05
