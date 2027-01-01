#!/bin/bash
# hgt7g (25 Dec 2026): third consolidation for the coordinator's owner-goal bar (movers, hard, mloop, hairpin within ~3 of el2c 600).
# BASE = winner of hgt7e/hgt7f (argument 1). el2c's element shares exactly (ldl 0.2, hg 0.15, bobbing 0.2, sliding 0.2, moving 0.1,
# mloop 0.15, hairpin 0.12, long 0.2, pl3 0.35), old_share 0.6, hg_gates 0.6. Horizontal gates held by imitation of the scripted
# pilot's d05 flights (HGatePilot, 1743 flights): --bc-coef 0.05 falling to 0 at 400, 10 % demonstration starts. lr 1e-4, 400 iterations.
# DEV/ENVS can be overridden (M1 Pro: ENVS=2048 RSS=13 BANK=4096 + sample_chunk=256).
cd "$(dirname "$0")/../.."
BASE=${1:?base checkpoint}; HOSTTRACK=${HOSTTRACK:-}
OLD=0.6 ITERS=400 DECAY=50 LRMAX=1e-4 RESET=0.10 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 $HOSTTRACK" EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=10 hg_vramp=0.8 hg_brake_dist=12 hg_start=0.1" \
  EXTRA_ARGS="--demos runs/hgate_demos/d05 --demo-source policy --demo-starts 0.1 --bc-coef 0.05 --bc-iters 400 --bc-gate 0 ${EXTRA_ARGS:-}" \
  exec bash runs/el/train_arm.sh ${NAME:-hgt7g} $BASE 205 ${DEV:-mps} 0.2 0.15 0.2 0.2 0.1
