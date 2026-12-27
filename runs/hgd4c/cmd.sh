#!/bin/bash
# hgd4c (26 Dec 2026, M1 Pro): consolidation of hgd4 500 as hgd1c consolidated hgd1: old_share 0.65, element shares back to hgd1c's,
# online dive expert 0.1 -> 0 by 300, hg_start 0.1 (dives 0.5), lr 1.5e-4 decaying from 100, std -> 0.08; 400 iterations.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-2048} RSS=${RSS:-13} OLD=0.65 ITERS=400 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-4096} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-256}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--bc-dive-expert --bc-coef 0.1 --bc-iters 300" \
  exec bash runs/el/train_arm.sh hgd4c runs/hgd4/ckpt_00500.pt 230 mps 0.2 0.25 0.2 0.2 0.1
