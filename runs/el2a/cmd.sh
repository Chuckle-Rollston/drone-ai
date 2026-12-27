#!/bin/bash
# el2a (25 Dec 2026, Studio, worktree elements2 = elements + perf e179585): from el1a 1200 (passes, old_hard 89.7 / gen2 84.2,
# loop-de-loop 87 %). Horizontal gates version 2 ramped in from 0 to 0.3 over 400 iterations (the other element shares at their
# el1a values from the start), 16384-layout banks every 4800 steps (100 iterations), lr 2e-4 decaying from 600, std 0.12 -> 0.08.
cd "$(dirname "$0")/../.."
OLD=0.45 ITERS=1000 DECAY=600 RESET=0.12 ELEM_RAMP=400 RAMP_KEYS=hg_share BANK=16384 BANK_STEPS=4800 \
  exec bash runs/el/train_arm.sh el2a runs/el1a/ckpt_01200.pt 161 mps 0.3 0.3 0.3 0.3 0.15
