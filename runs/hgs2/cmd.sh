#!/bin/bash
# hgs2 (25 Dec 2026, M1 Max): second speed step, from hgs1 400 (full rule passed, 0.792 s per gate, roll/pitch chatter 0.032 / 0.034).
# Speed rewards to about three quarters of el2c: r_gate_fast 45, r_lap_fast 38, r_time 0.025, k_near 0.75, near_clear 0.4 (hgs1: 30, 25,
# 0.02, 1.0, 0.45); k_smooth 0.4, k_rate 0.001, k_view 0.3 kept (chatter target <= ~0.05).
# Mix as hgc1d (old_share 0.65, el2c element shares, hg 0.25 with hg_gates 0.6), d05 imitation 0.02 -> 0 at 300, 5 % demo starts.
# Critic warm-up 10 (rewards change), lr 1.5e-4 decaying from 100, std 0.12 -> 0.08; 4096 envs, 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.65 ITERS=400 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=10 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="r_gate_fast=45 r_lap_fast=38 r_time=0.025 k_near=0.75 near_clear=0.4 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgs2 runs/hgs1/ckpt_00400.pt 215 mps 0.2 0.25 0.2 0.2 0.1
