#!/bin/bash
# ct1a (25 Dec 2026, Studio, student-el line): a "camera-friendly" teacher for distillation. Fine-tunes el2c 600 on el2c's own course mix
# (so nothing is forgotten) with the speed terms OFF (r_gate_fast 0, r_lap_fast 0, r_time 0.01 = the pre-fs default) and a stronger
# near-miss cost (k_near 1.0 within 0.5 m instead of 0.5 within 0.3 m), so it flies a calmer line with wider obstacle margins.
# Why: s2x (fs3a) and s2z (el2c) both dropped at iteration 100 after switching from sp1e (pre-speed teacher) and recovered only partly;
# students crash mostly on cylinders and gate frames. Consolidation recipe, critic warm-up 30 (reward changed), 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=400 DECAY=50 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=30 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.0 near_clear=0.5" \
  exec bash runs/el/train_arm.sh ct1a runs/teachers/el2c_00600.pt 401 mps 0.2 0.15 0.2 0.2 0.1
