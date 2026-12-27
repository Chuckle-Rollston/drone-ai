#!/bin/bash
# hgd4 (26 Dec 2026, M1 Pro): a different dive lever. Three imitation runs of the pilot's recorded dive flights (hgd1-hgd3) did not raise
# dives (8.5 / 2.5 / 3.4 % of diving gates on hgdive). Here the expert is online: pilot.DiveExpert replans from the policy's own state
# within 20 m of each diving gate and labels those states (DAgger-style, --bc-dive-expert), weight 0.5 -> 0 by 500 (online loss is
# averaged over all samples, and only dive approaches carry weight). From hgd1c 500 (the best dive rate, passes the full rule) with its
# shaping (hg_wp 1.2), the braking of hgd2/3 (k_hg_speed 0.5 above 7 m/s within 15 m), hg_start 0.4 -> 0.15, every warm start before a
# diving gate; dive05 demo starts 0.1 (states only, no offline imitation); old_share 0.3, hg_share 0.6, hg_climb 0.2; 500 iterations.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-2048} RSS=${RSS:-13} OLD=0.3 ITERS=500 DECAY=0 LRMAX=1.5e-4 RESET=0.15 ELEM_RAMP=0 WARM=0 ML=0.1 HP=0.1 LG=0.15 PL3=0.25 BANK=${BANK:-4096} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.2 sample_chunk=${CHUNK:-256}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.4 hg_start_dive=1.0" \
  EXTRA_ARGS="--hg-start-end 0.15 --demos runs/hgate_demos/dive05 --demo-source policy --demo-starts 0.1 --bc-no-demos --bc-dive-expert --bc-coef 0.5 --bc-iters 500" \
  exec bash runs/el/train_arm.sh hgd4 runs/hgd1c/ckpt_00500.pt 229 mps 0.1 0.6 0.1 0.1 0.1
