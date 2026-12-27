#!/bin/bash
# hgd1 (25 Dec 2026, M1 Pro): dive push from hgc1d 500, hgc1's recipe aimed at dives. Horizontal gates on 0.9 of courses, hg_climb 0.2
# (diving preferred where height allows: dives follow a climb), hg_gates 0.6, hg_max 3, old_share 0.1; warm starts hg_start 0.3 -> 0.1,
# 80 % of them before the first DIVING gate (EnvCfg.hg_start_dive). Imitation of the scripted pilot's dive flights plus the d05 climb
# flights (runs/hgate_demos/mixdive: dive05 + d05) 0.05 -> 0 at 500, 10 % demonstration starts. ct3b's calm and smooth terms kept.
# 2048 envs, 4096 banks, sample_chunk 256; 500 iterations. Consolidated afterwards as hgd1c.
cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.2 sample_chunk=256" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.3 hg_start_dive=0.8" \
  EXTRA_ARGS="--hg-start-end 0.1 --demos runs/hgate_demos/mixdive --demo-source policy --demo-starts 0.1 --bc-coef 0.05 --bc-iters 500 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgd1 runs/hgc1d/ckpt_00500.pt 213 mps 0.05 0.9 0.05 0.05 0.05
