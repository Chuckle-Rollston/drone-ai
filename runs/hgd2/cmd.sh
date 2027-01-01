#!/bin/bash
# hgd2 (25 Dec 2026, M1 Pro): second dive push, from hgd1c 500 (full rule passed; dives 8.5 % on hgdive). hgate_diag on hgdive: failed
# dives arrive at ~18 m/s (feasible ~7.4) and only ~10 deg down at 1.5 m; 312 of 397 failures hit the frame. Changes against hgd1:
# - many more dives in training: gate heights 3-6.5 m (gen_gate_z) and hg_climb 0, so dives fit after the first climb;
# - half the resets start before a diving gate (hg_start 0.5 -> 0.2, hg_start_dive 1.0);
# - much stronger braking: k_hg_speed 0.5 above 7 m/s + 1.0 m/s per m, within 15 m (hgd1: 0.2, 10 + 0.8 d, 12 m);
# - imitation of the pilot's dive flights only (dive05, 1775 flights) 0.1 -> 0 at 500, 15 % demonstration starts.
# old_share 0.1, hg_share 0.9, hg_gates 0.6, hg_max 3; calm and smooth terms (k_smooth 0.4). 2048 envs, sample_chunk 256; 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.1 ITERS=500 DECAY=0 RESET=0.2 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.0 gen_gate_z=3.0,6.5 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.5 hg_start_dive=1.0" \
  EXTRA_ARGS="--hg-start-end 0.2 --demos runs/hgate_demos/dive05 --demo-source policy --demo-starts 0.15 --bc-coef 0.1 --bc-iters 500 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgd2 runs/hgd1c/ckpt_00500.pt 218 mps 0.05 0.9 0.05 0.05 0.05
