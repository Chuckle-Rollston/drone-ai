#!/bin/bash
# el3d (25 Dec 2026, M1 Max): from el3c 600 (actor_motion on). Goal: recover multi-loop / hard to el2c 600's level while keeping el3c's
# sliding-gate gains. Consolidation recipe (old_share 0.6, lr 1.5e-4 decaying from 100, std 0.12 -> 0.08, no ramp), 600 iterations;
# mloop 0.3 and hairpin 0.25 (el3c 0.15 / 0.12), sliding gates 0.3, bobbing 0.3, moving 0.25, ldl 0.2, horizontal gates 0.15.
cd "$(dirname "$0")/../.."
OLD=0.6 ITERS=600 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.25 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="actor_motion=1" exec bash runs/el/train_arm.sh el3d runs/el3c/ckpt_00600.pt 173 mps 0.2 0.15 0.3 0.3 0.25
