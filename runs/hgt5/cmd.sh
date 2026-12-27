#!/bin/bash
# hgt5 (25 Dec 2026, M1 Pro, ~/drone-ai-remote/elements2): second horizontal-gate arm beside hgt4 (Studio, 35 deg line). Idea A of the
# coordinator's two: a 60 deg approach line (hg_wp 2.5 m back, so ~1.25 m behind and ~2.2 m below a climbing gate, about the approach
# height for the generator's 1.5-2.5 m rise). Chosen over a "slow zone" observation because it needs no new input (graft, students) and,
# with hgt4, gives two points on the slant: steeper = more height tolerance at the crossing, sharper pull-up. Otherwise as hgt4: no
# braking ramp, no vertical bonus, full gate bonus, warm-up starts 0.2 -> 0.05, std 0.2, horizontal gates 0.25, old_share 0.5,
# 400 iterations. 16 GB laptop: 2048 envs, 4096-layout banks, sample_chunk 256 (tw1c), --max-rss-gb 13 (RSS).

cd "$(dirname "$0")/../.."
ENVS=2048 RSS=13 OLD=0.5 ITERS=400 DECAY=0 RESET=0.2 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=4096 BANK_STEPS=4800 \
  EXTRA_TRACK="sample_chunk=256" EXTRA_SET="hg_wp=2.5 hg_wp_angle=60 hg_wp_tol=1.0 hg_flat_fast=1 hg_start=0.2" \
  EXTRA_ARGS="--hg-start-end 0.05" exec bash runs/el/train_arm.sh hgt5 runs/el2c/ckpt_00600.pt 195 mps 0.2 0.25 0.2 0.2 0.1
