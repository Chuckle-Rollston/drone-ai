#!/bin/bash
# hgu2 (26 Dec 2026): one teacher good at everything, arm A. From the best all-round teacher hgd4c 400 (passes the full rule, chatter
# 0.024) with the sliding-gate recipe that worked on the hgm line (hgm3 -> hgm4c: mgate_hard 15.4 -> 24.6): actor motion inputs grafted
# at zero, timing-oracle imitation (runs/mgate_demos/o05) 0.05 -> 0 by 400, 10 % demonstration starts. hgd4c's course mix (old 0.6,
# mloop 0.2, hairpin 0.15, long 0.2, pl3 0.35, ldl 0.2, hg 0.3, bobbing 0.25) with sliding gates 0.45 and moving obstacles 0.2 (hgm3's
# wider motion ranges), hgd4c's rewards with k_smooth 0.5; lr 1.5e-4; 400 iterations. hgu2c consolidates.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.6 ITERS=400 DECAY=0 LRMAX=1.5e-4 RESET=0.10 FSTD=0.10 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.15 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.5 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.1 --bc-coef 0.05 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgu2 runs/hgd4c/ckpt_00400.pt 232 mps 0.2 0.3 0.25 0.45 0.2
