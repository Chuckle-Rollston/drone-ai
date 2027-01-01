#!/bin/bash
# el3e (25 Dec 2026, M1 Max): el3d 600 was still recovering (old_hard 83.1 -> 82.1 -> 85.3, gen2 78.1 -> 80.9 over 200/400/600; el2c
# recovered between 400 and 600 the same way). Polish: old_share 0.7, lr 1e-4 decaying from 50, std 0.1 -> 0.07, el3d's element shares
# (mloop 0.3, hairpin 0.25, sliding 0.3, bobbing 0.3, moving 0.25, ldl 0.2, horizontal 0.15), actor_motion on, 400 iterations.
cd "$(dirname "$0")/../.."
OLD=0.7 ITERS=400 DECAY=50 LRMAX=1e-4 RESET=0.1 FSTD=0.07 ELEM_RAMP=0 WARM=0 ML=0.3 HP=0.25 LG=0.2 PL3=0.35 BANK=16384 BANK_STEPS=4800 \
  EXTRA_SET="actor_motion=1" exec bash runs/el/train_arm.sh el3e runs/el3d/ckpt_00600.pt 174 mps 0.2 0.15 0.3 0.3 0.25
