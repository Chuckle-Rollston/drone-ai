#!/bin/bash
# hgu1 (26 Dec 2026): one teacher good at everything, arm B. Consolidates the first hgm sliding-gate teacher that passes the full rule with
# chatter <= 0.05 (BASE, picked by runs/el/driver31.sh; hgm4c 300 / 200 or hgm5 400) with the best all-round teacher's mix (hgd4c:
# old 0.65, mloop 0.15 -> 0.2, hairpin 0.12 -> 0.15, long 0.2, pl3 0.35, ldl 0.2, hg 0.3, bobbing 0.2) keeping sliding gates 0.35 and
# moving obstacles 0.15 (hgm ranges); the hgm rewards (k_smooth 0.6, actor_motion); light oracle imitation 0.01 -> 0 by 300 and 5 %
# demonstration starts; lr 1e-4 decaying from 100, std -> 0.08; 400 iterations. Laptop settings from the environment.
cd "$(dirname "$0")/../.."
BASE=${BASE:?set BASE}
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=400 DECAY=100 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.15 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.6 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.05 --bc-coef 0.01 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgu1 $BASE 234 mps 0.2 0.3 0.2 0.35 0.15
