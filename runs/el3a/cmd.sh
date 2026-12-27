#!/bin/bash
# el3a (25 Dec 2026, M1 Max, worktree elements2 + actor_motion): from el1a 1200. The actor also sees the velocities of the next two
# gates and of the obstacle slots (EnvCfg.actor_motion, zero-initialised columns: acts as el1a at iteration 0). el2a's recipe
# (horizontal gates version 2 ramped 0 -> 0.3 over 400 iterations) with more sliding gates (0.4), bobbing blocks (0.35) and obstacles
# moving in plan (0.25); old_share 0.45; 16384-layout banks every 4800 steps; 1000 iterations.
cd "$(dirname "$0")/../.."
OLD=0.45 ITERS=1000 DECAY=600 RESET=0.12 ELEM_RAMP=400 RAMP_KEYS=hg_share BANK=16384 BANK_STEPS=4800 EXTRA_SET="actor_motion=1" \
  exec bash runs/el/train_arm.sh el3a runs/el1a/ckpt_01200.pt 171 mps 0.3 0.3 0.35 0.4 0.25
