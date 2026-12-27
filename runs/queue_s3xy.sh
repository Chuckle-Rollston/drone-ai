#!/bin/bash
# s3x / s3y from s3v last600 (student base, md5 in LOG.md), s3r's mix (pl3 0.35, split 0.25, level 0.4, hg 0.15), 600 iterations, 512 envs,
# 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each. Teacher A/B: s3x hgd4c 400 (chain teacher), s3y hgu2c 300 (s3u: best level/gaps/ldl).
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3v_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3x runs/teachers/hgd4c_00400.pt
launch s3y runs/teachers/hgu2c_00300.pt
