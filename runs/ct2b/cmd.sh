#!/bin/bash
# ct2b (25 Dec 2026, Studio, student-el line): slower still, from ct2a 300: k_vmax 0.1 above vmax 13 m/s, k_view 0.3 and k_near 1.5 /
# 0.6 m as ct1b (ct1b beat ct1a everywhere); speed terms off; same mix and recipe, 300 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=300 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=10 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_vmax=0.1 vmax=13" \
  exec bash runs/el/train_arm.sh ct2b runs/teachers/ct2a_00300.pt 404 mps 0.2 0.15 0.2 0.2 0.1
