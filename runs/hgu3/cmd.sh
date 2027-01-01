#!/bin/bash
# hgu3 (26 Dec 2026 07:15): smooth sliding-gate teacher for students. hgu2c (from hgd4c 400, calm rewards) is smooth (chatter 0.023 /
# 0.024), passes old_hard/gen2 easily (96.3 / 88.9 at 200) and has the best movers_hard so far (63.9-65.7), but mgate_hard only 15.3
# (hgm5 400: 26.6 at chatter 0.049). The hgm line needed ~1000 iterations with actor motion inputs and the oracle to get there; hgu2 had
# 400 + 300 since the graft. So: continue hgu2c 300 with hgu2's calm rewards and k_smooth 0.5 (as hgu2: 0.023), more sliding gates (0.6 of
# courses, period 1.5-3.5 s like mgate_hard), oracle imitation 0.04 -> 0 by 500, 10 % demonstration starts; old 0.6; lr 1.2e-4
# decaying from 400, std -> 0.08; 600 iterations. Laptop settings from the environment.
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.6 ITERS=600 DECAY=400 LRMAX=1.2e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.15 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,3.5 sample_chunk=${CHUNK:-512}" \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.5 actor_motion=1 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5" \
  EXTRA_ARGS="--demos runs/mgate_demos/o05 --demo-source policy --demo-starts 0.1 --bc-coef 0.04 --bc-iters 500 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgu3 runs/hgu2c/ckpt_00300.pt 238 mps 0.2 0.3 0.25 0.6 0.2
