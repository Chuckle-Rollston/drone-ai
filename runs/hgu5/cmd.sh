#!/bin/bash
# hgu5 (26 Dec 2026 18:45, M1 Pro): from hgu4 400 (everything2 67.9, chatter 0.023, but mgate_hard stuck at ~17 through hgu2, hgu2c, hgu3, hgu4) with the imitation strength that lifted the hgm line (hgm4: 0.05 -> 0 by 400, 10 % demo starts), keeping hgu4's mix (sliding 0.4, period 1.5-4) and calm rewards (k_smooth 0.5); old 0.65;
# lr 1e-4 decaying from 200, std -> 0.08; 400 iterations.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=400 DECAY=200 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.15 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.5 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.1 --bc-coef 0.05 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgu5 runs/hgu4/ckpt_00400.pt 248 mps 0.2 0.3 0.25 0.4 0.2
