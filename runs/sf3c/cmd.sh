#!/bin/bash
# sf3c (27 Dec 2026, M1 Pro): knob fine-tune from sf1c 600 (safety worktree, runs/teachers/sf1c_00600.pt) with sf1c's own rewards and knob
# settings (safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16, k_smooth 0.4), moderate increases of the owner's weakest items (hgate, ldl, vmove/movers, multi-loops), sliding gates halved.
# Course shares (sf1c: ldl 0.2, hg 0.25, vmove 0.2, mg 0.2, move 0.1, mloop 0.15, hairpin 0.12): ldl 0.3, hg 0.35, vmove 0.3, mg 0.1, move 0.15, mloop 0.22, hairpin 0.12.
# lr 1.5e-4 (sf1c's own) decaying from 300, 600 iterations, checkpoints every 100, seed 323: sf3a at lr 5e-5 / 400 barely moved the targeted sets.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-600} DECAY=300 LRMAX=1.5e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.22 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="" \
  exec bash runs/el/train_arm.sh sf3c runs/teachers/sf1c_00600.pt 323 mps 0.3 0.35 0.3 0.1 0.15
