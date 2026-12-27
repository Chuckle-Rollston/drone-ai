#!/bin/bash
# fs3 (24 Dec 2026): two speed teachers from fs2a ckpt_00800, the fs2 course mix (train_arm.sh, OLD=0.5), 1000 iterations,
# reset std 0.15, lr max 2e-4, lr decay from 600, final std 0.08, 30 critic-only warm-up iterations (the reward changed).
# Success rule and the 0.5 s stop after the last gate unchanged.
#   fs3a "fast but safe"     : r_gate_fast 60, r_lap_fast 50 (lap_ref 1.0 s/gate), near-miss k_near 0.5 below 0.3 m, r_crash 30
#   fs3b "speed over all"    : r_gate_fast 120, r_lap_fast 150, r_crash 5, k_smooth 0.0015 (1/10), k_rate 0, rew_scale 0.05
FS3A="r_gate_fast=60 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=50 lap_ref=1.0 k_near=0.5 near_clear=0.3 --critic-warmup 30"
FS3B="r_gate_fast=120 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=150 lap_ref=1.0 r_crash=5 k_smooth=0.0015 k_rate=0 rew_scale=0.05 --critic-warmup 30"
export OLD=0.5 RESET=0.15 FSTD=0.08 LRMAX=2e-4 DECAY=600 ITERS=1000
case $1 in
  fs3a) exec bash runs/fs1/train_arm.sh fs3a runs/fs2a/ckpt_00800.pt 131 mps "$FS3A" ;;
  fs3b) exec bash runs/fs1/train_arm.sh fs3b runs/fs_base/fs2a_00800.pt 132 mps "$FS3B" ;;
esac
