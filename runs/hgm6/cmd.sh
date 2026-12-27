#!/bin/bash
# hgm6 (26 Dec 2026 06:50, M1 Pro): continuation of hgm5 400 (passes, mgate_hard 26.6, hgate2 51.8 the weakest set). Imitation of the oracle (o05) AND the horizontal-gate pilot (d05) flights, runs/mgate_demos/mixhg, 0.03 -> 0 by 400, demo starts 0.1; hg_share 0.35;
# lr 1e-4 decaying from 200, std -> 0.08; 400 iterations.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.55 ITERS=400 DECAY=200 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.6 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/mgate_demos/mixhg --demo-source policy --demo-starts 0.1 --bc-coef 0.03 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgm6 runs/hgm5/ckpt_00400.pt 235 mps 0.15 0.35 0.35 0.55 0.25
