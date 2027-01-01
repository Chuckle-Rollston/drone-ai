#!/bin/bash
# hgd3 (25 Dec 2026, M1 Pro): third dive push, from hgd1c 500. hgd2 (same settings with the vertical waypoint) made dives worse
# (0.7 %). The failure clips (media/dive_diagnostic_hgd1c_500_20261225) show why: the 1.2 m waypoint above the gate is almost at
# approach height, so the drone flies flat and accelerates to ~19 m/s at it, then cannot turn down. Here the waypoint is hgt6's slanted
# line (hg_wp 3, hg_wp_angle 35, tol 1): ~2.5 m back and ~1.7 m above the gate on a 35 deg descent line, so the descent starts early.
# Otherwise as hgd2: gate heights 3-6.5 m, hg_climb 0, warm starts before dives, braking above 7 + 1.0 d m/s within 15 m, dive05
# imitation 0.1, 15 % demonstration starts, old_share 0.1, calm and smooth terms; 2048 envs; 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.1 ITERS=500 DECAY=0 RESET=0.2 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.0 gen_gate_z=3.0,6.5 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=3.0 hg_wp_angle=35 hg_wp_tol=1.0 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.5 hg_start_dive=1.0" \
  EXTRA_ARGS="--hg-start-end 0.2 --demos runs/hgate_demos/dive05 --demo-source policy --demo-starts 0.15 --bc-coef 0.1 --bc-iters 500 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgd3 runs/hgd1c/ckpt_00500.pt 222 mps 0.05 0.9 0.05 0.05 0.05
