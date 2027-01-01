#!/bin/bash
# sf3h (27 Dec 2026, M1 Pro): horizontal gates in the sf3b lineage. From sf3b 400 with sf3b's rewards, knob (k_smooth 0.4) and mix, except
# horizontal gates: hg share 0.45 -> 0.6 and climbing ones 0.35 -> 0.7 of them (sf3b passes 82 % of climbing gates and <1 % of diving ones;
# climb-only hgate courses succeed 55-59 %). Diagnosis in LOG.md 27 Dec 17:40. Shares: ldl 0.35, hg 0.6, vmove 0.35, mg 0.05, move 0.2, mloop 0.3, hairpin 0.12.
# lr 5e-5 decaying from 150, 400 iterations, checkpoints every 100, seed 328.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-400} DECAY=150 LRMAX=5e-5 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.7 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="" \
  exec bash runs/el/train_arm.sh sf3h runs/teachers/sf3b_00400.pt 328 mps 0.35 0.6 0.35 0.05 0.2
