#!/bin/bash
# sf3f (27 Dec 2026, M1 Pro): long moving-obstacle run (main: on the sf line training length, not course share, was the lever for sliding
# gates, sf4b 14 -> 22.7 over 1200 iterations). From sf3e 400 (actor_motion already grafted; knob last), sf3b's mix with moving obstacles
# dominant (move 0.35, vmove 0.4; ldl 0.35, mloop 0.3, hairpin 0.12, hgate 0.45 kept at sf3b's levels; mg 0.05), knob and rewards as sf3b
# except k_smooth 0.55 (kept chatter low on sf4c). lr 1e-4 decaying from 600, 1200 iterations, std 0.10 -> 0.08, checkpoints every 100, seed 326.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-1200} DECAY=600 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.55 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="" \
  exec bash runs/el/train_arm.sh sf3f runs/sf3e/ckpt_00400.pt 326 mps 0.35 0.45 0.4 0.05 0.35
