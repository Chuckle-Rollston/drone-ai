#!/bin/bash
# ct3a (25 Dec 2026, Studio, student-el line): a SMOOTH camera teacher. Check (scratchpad smooth.py, level no-pole courses, seed 11):
# mean per-step |a_t - a_t-1| (thrust, roll, pitch, yaw): sp1e 0.019/0.047/0.038/0.022 (the teacher every good student came from),
# el2c 0.034/0.118/0.102/0.077, ct2a 0.084/0.121/0.107/0.077, student p1_regular 0.017/0.067/0.046/0.018. The elements-line
# teachers chatter 2-3x more than sp1e, which matches the doubled imitation loss (0.10 vs 0.055) and the student dips after each
# teacher switch. From ct1b 300 (best calm teacher) with k_smooth 0.15 (was 0.015) and k_rate 0.001 (was 0.0002), ct1b's other
# settings, same mix and recipe, critic warm-up 20, 300 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=300 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=20 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.15 k_rate=0.001" \
  exec bash runs/el/train_arm.sh ct3a runs/teachers/ct1b_00300.pt 405 mps 0.2 0.15 0.2 0.2 0.1
