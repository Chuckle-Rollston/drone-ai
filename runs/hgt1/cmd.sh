#!/bin/bash
# hgt1 (25 Dec 2026, Studio, run beside hgt0 and el2c because the M1 Max has el3c): short test of the horizontal-gate shaping, from el2a 1000. Horizontal gates on half the courses (no
# ramp), approach waypoint 1.2 m before the opening on its axis (hg_wp, accepted within 0.5 m), vertical-pass bonus k_hg_align 15;
# other elements moderate; 2048 envs, 300 iterations, saves every 100. Control: hgt0 (same without the shaping), Studio.
cd "$(dirname "$0")/../.."
ENVS=2048 OLD=0.45 ITERS=300 DECAY=0 RESET=0.12 ELEM_RAMP=0 WARM=0 BANK=8192 BANK_STEPS=4800 EXTRA_SET="hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15" \
  exec bash runs/el/train_arm.sh hgt1 runs/el2a/ckpt_01000.pt 181 mps 0.2 0.5 0.2 0.2 0.1
