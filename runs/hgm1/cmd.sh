#!/bin/bash
# hgm1 (25 Dec 2026, M1 Max): moving-element push from hgs1 400 (the smoother of the speed line: chatter 0.032 / 0.034; movers 71.9).
# Owner: "more obstacles which move, with blocks which move up and down, as well as gates which move". Shares raised (moving obstacles
# 0.35, bobbing blocks 0.45, sliding gates 0.4, hairpin 0.18, multi-loop 0.2, so many of those carry movers too; old_share 0.45) and a
# harder tier through wider ranges: 90 % of obstacles move, plan speed up to 2 m/s and amplitude up to 3.5 m, bobbing up to 2 m/s and
# 1.8 m, sliding gates 0.5 of eligible gates, travel up to 3 m, period down to 1.5 s. hgs1's rewards (k_smooth 0.4), d05 imitation
# 0.02 -> 0 at 300 to hold horizontal gates. lr 1.5e-4, 4096 envs, 400 iterations; consolidated as hgm1c.
cd "$(dirname "$0")/../.."
OLD=0.45 ITERS=400 DECAY=150 LRMAX=1.5e-4 RESET=0.15 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.2 HP=0.18 LG=0.2 PL3=0.25 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 move_frac=0.9 move_speed=0.2,2.0 move_amp=0.5,3.5 vmove_frac=0.9 vmove_amp=0.3,1.8 vmove_speed=0.3,2.0 mg_gates=0.5 mg_travel=0.5,3.0 mg_period=1.5,5.0" EXTRA_SET="r_gate_fast=30 r_lap_fast=25 r_time=0.02 k_near=1.0 near_clear=0.45 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.05 --bc-coef 0.02 --bc-iters 300 --bc-gate 0" \
  exec bash runs/el/train_arm.sh hgm1 runs/hgs1/ckpt_00400.pt 216 mps 0.15 0.15 0.45 0.4 0.35
