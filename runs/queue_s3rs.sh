#!/bin/bash
# s3r / s3s from s3p best600 (student base, md5 d78cf443), teacher hgd4c 400 for both, 600 iterations, 512 envs, 8 chunks, lr 5e-5,
# mid_start 0.3, level 0.4, hg 0.15, after_se.sh each.
#   s3r: split 0.15 -> 0.25 (split-S element fell from 67.1 (s3l) to 63-64 (s3o/s3p))
#   s3s: control, s3p's mix unchanged (continuation; isolates the split share)
cd "$(dirname "$0")/.."
BASE="pl3_share=0.35 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$BASE $2" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3p_best600.pt runs/teachers/hgd4c_00400.pt 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid extra '$2' $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3r "split_share=0.25"
launch s3s "split_share=0.15"
