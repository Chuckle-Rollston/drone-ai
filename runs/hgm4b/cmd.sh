#!/bin/bash
# hgm4b (26 Dec 2026, M1 Pro): second arm of hgm4 from hgm3 600 (BASE) with twice the imitation (0.1 -> 0 by 400) and twice the demonstration starts (0.2), seed 227; otherwise as hgm4 (see runs/hgm4/cmd.sh).
# Imitation of the timing oracle's flights (runs/mgate_demos/o05, MGateOraclePilot on courses with sliding gates, flight files that
# keep the gates' motion) at 0.05 -> 0 by iteration 400, plus 10 % demonstration starts (resets into the oracle's states, gates where
# they were then). Sliding gates on 0.6 of courses (0.6 of eligible gates, travel 0.5-3 m, period 1.5-4 s), bobbing 0.35, moving 0.25,
# old_share 0.5; hgm3's rewards with k_smooth 0.6 and actor_motion; lr 1.5e-4; 400 iterations. hgm4c consolidates.
# Laptop settings: ENVS / RSS / BANK / CHUNK from the environment (M1 Pro: ENVS=2048 RSS=13 BANK=4096 CHUNK=256).
cd "$(dirname "$0")/../.."
BASE=${BASE:-runs/hgm2/ckpt_00400.pt}
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.5 ITERS=400 DECAY=0 LRMAX=1.5e-4 RESET=0.10 FSTD=0.10 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.6 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.2 --bc-coef 0.1 --bc-iters 400 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgm4b $BASE 227 mps 0.15 0.2 0.35 0.6 0.25
