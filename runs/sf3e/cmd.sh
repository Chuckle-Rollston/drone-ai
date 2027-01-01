#!/bin/bash
# sf3e (27 Dec 2026, M1 Pro): moving obstacles via motion inputs. From sf3b 400 (the knob teacher; its actor never saw obstacle or gate
# velocities) with actor_motion=1 grafted at zero in front of the knob (train.py keep_last, safety merge a193591): next two gates' velocities and every
# obstacle slot's velocity (incl. bobbing boxes). Rewards and knob as sf3b / sf1c; movers and vmove raised (move 0.2 -> 0.25, vmove 0.35 -> 0.4),
# sliding gates kept at 0.05 (students cannot use them, though the inputs also show gate velocities).
# Course shares: ldl 0.35, hg 0.45, vmove 0.4, mg 0.05, move 0.25, mloop 0.3, hairpin 0.12.
# lr 5e-5 decaying from 150, std 0.10 -> 0.08, no critic warm-up (critic unchanged by the graft), 400 iterations, checkpoints every 100, seed 325.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-400} DECAY=150 LRMAX=5e-5 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="" \
  exec bash runs/el/train_arm.sh sf3e runs/teachers/sf3b_00400.pt 325 mps 0.35 0.45 0.4 0.05 0.25
