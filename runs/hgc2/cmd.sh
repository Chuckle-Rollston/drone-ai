#!/bin/bash
# hgc2 (25 Dec 2026, M1 Max): hgt7's horizontal-gate push (old_share 0.1, hg_share 0.9, hg_gates 0.6, hg_start 0.3 -> 0.1) on the
# student agent's calm, smooth teacher ct3b 300 (runs/ctx/ct3b), ct3b's terms kept. Same as hgc1 (M1 Pro) but WITHOUT imitation or
# demonstration starts, 4096 envs: tests whether the d05 imitation hurt hgt7s. 500 iterations; needs a consolidation afterwards.
cd "$(dirname "$0")/../.."
OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1" \
  exec bash runs/el/train_arm.sh hgc2 runs/ctx/ct3b/ckpt_00300.pt 209 mps 0.05 0.9 0.05 0.05 0.05
