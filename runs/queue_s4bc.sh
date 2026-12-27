#!/bin/bash
# s4b / s4c from s3z last600 (student base), teacher hgd4c 400 for both, s3z's mix (pl3 0.35, split 0.25, level 0.4, hg 0.15, hp 0.12),
# 600 iterations, 512 envs, 8 chunks, mid_start 0.3, after_se.sh each. One variable: learning rate.
#   s4b: lr 5e-5 (control, continuation)   s4c: lr 2.5e-5 (polish; s2r-style low-lr consolidation gained beyond noise before)
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3z_last600.pt runs/teachers/hgd4c_00400.pt 600 $2 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid lr $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s4b 5e-5
launch s4c 2.5e-5
