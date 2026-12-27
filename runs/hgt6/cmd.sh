#!/bin/bash
# hgt6 (25 Dec 2026, Studio): horizontal-gate PROBE. hgt1-5 (waypoints vertical / 35 / 60 deg, braking, warm starts) all left the approach
# unchanged (~16-18 m/s, ~11 deg climb, 10-15 % climb pass). Probe: can the policy change it at all under heavy exposure? Horizontal
# gates on 0.9 of generator courses, up to 3 per course (hg_gates 0.6), old_share 0.1, other elements 0.05; 35 deg waypoint
# (hg_wp 3, tolerance 1), full gate bonus, warm-up starts 0.3 -> 0.1, std 0.25; 500 iterations from el2c 600. Not a candidate (it
# will forget); judged on hgate2 climb pass and warm-start pass. Companions: hgt7 (M1 Max, vertical waypoint + braking ramp), hgt8 (M1
# Pro, larger turn radius 2.4-3 m).
cd "$(dirname "$0")/../.."
ENVS=4096 OLD=0.1 ITERS=500 DECAY=0 RESET=0.25 ELEM_RAMP=0 WARM=0 ML=0.05 HP=0.05 LG=0.05 PL3=0.1 BANK=16384 BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3" EXTRA_SET="hg_wp=3.0 hg_wp_angle=35 hg_wp_tol=1.0 hg_flat_fast=1 hg_start=0.3" \
  EXTRA_ARGS="--hg-start-end 0.1" exec bash runs/el/train_arm.sh hgt6 runs/el2c/ckpt_00600.pt 196 mps 0.05 0.9 0.05 0.05 0.05
