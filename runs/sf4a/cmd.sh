#!/bin/bash
# sf4a (27 Dec 2026, M1 Max): sliding gates in the sf1c (hgd4c) lineage, so a student that shares sf1c's style can learn them.
# From sf1c 600 (the knob teacher), knob and rewards unchanged (safety_obs 4, sf_fast 0.5, sf_slow 0.01 above 16 m/s, k_smooth 0.4).
# Changes: sliding gates on 0.4 of courses (sf1c 0.2; hgm5n 0.35-0.45) with hgm's wider ranges (mg_gates 0.6, travel 0.5-3 m,
# period 1.5-4 s); the actor sees gate and obstacle velocities (actor_motion, grafted at zero in front of the knob, train.py
# keep_last); timing-oracle imitation (runs/mgate_demos/o05, from elements2, as hgm4/hgm5/hgu2) weight 0.04 falling to 0 by iteration
# 400, 10 % demonstration starts. The demos are all sliding-gate courses flown at one speed, so the imitation term only touches
# sliding-gate states, is labelled at the neutral knob s = 0.5 (column 0), and is gone for the last 200 iterations, where only the
# knob-conditioned reward acts. lr 1e-4 decaying from 200, 600 iterations, std reset 0.10 -> 0.08, critic warm-up 10. Rest of sf1c's mix.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-600} DECAY=200 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=10 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 actor_motion=1 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16 ${SF_SET:-}" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.1 --bc-coef ${BC:-0.04} --bc-iters 400 --bc-gate 0 --bc-knob 0.5 ${SF_ARGS:-}" \
  exec bash runs/el/train_arm.sh ${NAME:-sf4a} ${BASE:-runs/teachers/sf1c_00600.pt} ${SEED:-401} ${DEV:-mps} 0.2 0.25 0.2 ${MG:-0.4} 0.1
