#!/bin/bash
# hgs1 (25 Dec 2026, M1 Max): speed recovery from hgc1d 500 (the base: full rule passed, roll/pitch chatter 0.025 / 0.028, but 0.837 s
# per gate vs el2c 0.761). Speed rewards half back on (el2c: r_gate_fast 60, r_lap_fast 50, r_time 0.03, k_near 0.5, near_clear 0.3;
# ct3b/hgc1d: 0, 0, 0.01, 1.5, 0.6) -> 30, 25, 0.02, 1.0, 0.45; k_smooth 0.4, k_rate 0.001, k_view 0.3 kept (target chatter <= ~0.05).
# Mix as hgc1d (old_share 0.65, el2c element shares, hg 0.25 with hg_gates 0.6), d05 imitation 0.02 -> 0 at 300, 5 % demo starts.
# Critic warm-up 20 (rewards change), lr 1.5e-4 decaying from 100, std 0.12 -> 0.08; 4096 envs, 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.65 ITERS=400 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=20 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgs1 runs/hgc1d/ckpt_00500.pt 212 mps 0.2 0.25 0.2 0.2 0.1
