#!/bin/bash
# ct1b (25 Dec 2026, Studio, student-el line): calmer still, and camera-aware: from ct1a 400, k_view 0.3 (was 0.15: cost when the next
# gate leaves the 40 deg cone around the student's 45 deg camera axis), near-miss k_near 1.5 within 0.6 m (ct1a 1.0 / 0.5 m),
# speed terms off; same mix and consolidation recipe, critic warm-up 20, 300 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=300 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=20 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3" \
  exec bash runs/el/train_arm.sh ct1b runs/teachers/ct1a_00400.pt 402 mps 0.2 0.15 0.2 0.2 0.1
