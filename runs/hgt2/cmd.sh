#!/bin/bash
# hgt2 (25 Dec 2026, M1 Max): hgt1 (approach waypoint + vertical-pass bonus) plus braking: hgt1 still reached the horizontal gates at
# ~17 m/s against a feasible ~8 (r_gate_fast 60 with gate_tau 1 s pays for rushing each leg). Adds hg_flat_fast (full gate bonus on
# horizontal gates, so braking costs no bonus) and k_hg_speed 0.2 above hg_vcap 8 m/s within 4 m (plan) of a horizontal gate.
# Same base, shares, envs, length and seed as hgt1 (compare with hgt1 / hgt0, evaluated on the Studio).
cd "$(dirname "$0")/../.."
ENVS=2048 OLD=0.45 ITERS=300 DECAY=0 RESET=0.12 ELEM_RAMP=0 WARM=0 BANK=8192 BANK_STEPS=4800 \
  EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.2 hg_vcap=8 hg_brake_dist=4" \
  exec bash runs/el/train_arm.sh hgt2 runs/el2a/ckpt_01000.pt 181 mps 0.2 0.5 0.2 0.2 0.1
