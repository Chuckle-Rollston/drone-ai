#!/bin/bash
# sf2o (27 Dec 2026, queued on the M1 Max after the sf2n sweep): as sf2n with a stronger knob, since sf2n 600 spread only ~3 % in s/gate
# (sf1c ~9 %): lr 1.5e-4 (sf1c's), sf_fast 1.0, sf_slow 0.02 above 16 m/s. Below, the sf2n notes.: the sf1c safety-knob fine-tune, from hgm5n 300 (elements2; everything2 66.7,
# mgate_hard 31.4, chatter 0.027 / 0.024, hairpin 96.3) with hgm5n's own course mix and rewards, for the case where the student moves to
# hgm5n. Knob settings as sf1c (safety=1 safety_obs=4 sf_fast=1.0 sf_slow=0.02 sf_vsafe=16); critic warm-up 20; lr 1e-4 decaying from 300 (hgm5n: 5e-5; the knob needs larger steps),
# 600 iterations. hgm5n's mgate BC demos are left out: they were flown at one speed and would label every s the same.
# Launch: DEV=mps nohup bash runs/sf2n/cmd.sh > runs/sf2n/train.log 2>&1 &   (graft of the pre-knob checkpoint happens in --resume)
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-600} DECAY=300 LRMAX=1.5e-4 RESET=0.12 FSTD=0.07 ELEM_RAMP=0 WARM=20 ML=0.25 HP=0.2 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.8 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=1.0 sf_slow=0.02 sf_vsafe=16 ${SF_SET:-}" \
  EXTRA_ARGS="${SF_ARGS:-}" \
  exec bash runs/el/train_arm.sh ${NAME:-sf2o} ${BASE:-runs/teachers/hgm5n_00300.pt} ${SEED:-312} ${DEV:-mps} 0.35 0.45 0.25 0.35 0.2
