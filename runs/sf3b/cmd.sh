#!/bin/bash
# sf3b (27 Dec 2026, M1 Pro): knob fine-tune from sf1c 600 (safety worktree, runs/teachers/sf1c_00600.pt) with sf1c's own rewards and knob
# settings (safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16, k_smooth 0.4), stronger increases of the same items (second arm, after sf3a), sliding gates nearly off.
# Course shares (sf1c: ldl 0.2, hg 0.25, vmove 0.2, mg 0.2, move 0.1, mloop 0.15, hairpin 0.12): ldl 0.35, hg 0.45, vmove 0.35, mg 0.05, move 0.2, mloop 0.3, hairpin 0.12.
# lr 5e-5 decaying from 150, std 0.10 -> 0.08, no critic warm-up (the critic already knows s), 400 iterations, checkpoints every 100, seed 322.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-400} DECAY=150 LRMAX=5e-5 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="" \
  exec bash runs/el/train_arm.sh sf3b runs/teachers/sf1c_00600.pt 322 mps 0.35 0.45 0.35 0.05 0.2
