#!/bin/bash
# ct2a (25 Dec 2026, Studio, student-el line): a SLOWER camera teacher. Diagnosis (scripts/student_crash_diag.py, level no-pole courses,
# seed 11): p1_regular flies as fast as the teachers (mean 20.5 m/s vs ct1a 20.4) and hits gate frames at a median 25 m/s, 0.65 m off
# centre (side bars 222, top 93 of 325 crashes); ct1a succeeds 98.8 %. So: from ct1a 400 with a speed limit, k_vmax 0.05 above
# vmax 16 m/s (new EnvCfg term), plus ct1a's settings (speed terms off, k_near 1.0 / 0.5 m), same mix and recipe, 300 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=300 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=20 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.0 near_clear=0.5 k_vmax=0.05 vmax=16" \
  exec bash runs/el/train_arm.sh ct2a runs/teachers/ct1a_00400.pt 403 mps 0.2 0.15 0.2 0.2 0.1
