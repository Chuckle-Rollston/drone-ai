#!/bin/bash
# el2c (25 Dec 2026, Studio): consolidation of el2a 1000 (old_hard -2.4 vs el1a 1200), the fs2a / sp1e / hd1c recipe: old_share 0.6,
# lr 1.5e-4 decaying from 100, std 0.12 -> 0.08, no ramp, 600 iterations; element shares moderate (ldl 0.2, horizontal gates 0.15,
# bobbing 0.2, sliding 0.2, moving 0.1), mloop 0.15, hairpin 0.12, long 0.2, pl3 0.35.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=600 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  exec bash runs/el/train_arm.sh el2c runs/el2a/ckpt_01000.pt 162 mps 0.2 0.15 0.2 0.2 0.1
