#!/bin/bash
# hgt0 (25 Dec 2026, Studio): control for hgt1 (runs/hgt1/cmd.sh), the same run without the horizontal-gate shaping.
cd "$(dirname "$0")/../.."
ENVS=2048 OLD=0.45 ITERS=300 DECAY=0 RESET=0.12 ELEM_RAMP=0 WARM=0 BANK=8192 BANK_STEPS=4800 \
  exec bash runs/el/train_arm.sh hgt0 runs/el2a/ckpt_01000.pt 180 mps 0.2 0.5 0.2 0.2 0.1
