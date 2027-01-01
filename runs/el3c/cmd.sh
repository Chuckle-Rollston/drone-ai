#!/bin/bash
# el3c (25 Dec 2026, M1 Max): consolidation of el3a 1000 (actor_motion on), same recipe as el2c but sliding gates 0.3, bobbing 0.3,
# moving in plan 0.25 (the motion-input elements kept near 0.3).
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=600 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="actor_motion=1" exec bash runs/el/train_arm.sh el3c runs/el3a/ckpt_01000.pt 172 mps 0.2 0.15 0.3 0.3 0.25
