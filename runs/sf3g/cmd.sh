#!/bin/bash
# sf3g (27 Dec 2026, M1 Pro): self-imitation on moving obstacles. From sf3b 400, sf3b's mix, rewards and knob (k_smooth 0.4), plus imitation of
# sf3b's own noisy successes that took a different line on fresh movers / movers_hard layouts its deterministic flight fails (runs/self_demos/line_w,
# hard layouts (<= 3 / 16 successes) doubled), each imitated at the knob it was flown at (--bc-knob-info), weight 0.04 falling to 0 by iteration 240
# (60 %); 10 % demo starts from those flights. The demos are all moving-obstacle courses, so imitation only touches those states.
# Course shares (sf1c: ldl 0.2, hg 0.25, vmove 0.2, mg 0.2, move 0.1, mloop 0.15, hairpin 0.12): ldl 0.35, hg 0.45, vmove 0.35, mg 0.05, move 0.2, mloop 0.3, hairpin 0.12.
# lr 5e-5 decaying from 150, 400 iterations, checkpoints every 100, seed 327.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-400} DECAY=150 LRMAX=5e-5 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16" \
  EXTRA_ARGS="--demos runs/self_demos/line_w --demo-source policy --demo-starts 0.1 --bc-coef 0.04 --bc-iters 240 --bc-gate 0 --bc-knob-info" \
  exec bash runs/el/train_arm.sh sf3g runs/teachers/sf3b_00400.pt 327 mps 0.35 0.45 0.35 0.05 0.2
