#!/bin/bash
# s3z / s4a from s3x last600 (student base), s3r's mix with hairpin share 0.05 -> 0.12 in both arms (hgu2c students lose hairpin:
# s3u 54.5, s3y 45.9 vs hgd4c students 64-74), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each.
# Teacher A/B: s3z hgd4c 400, s4a hgu2c 300 (s3y: best pl3 50.0, level 77.0, gaps 83.2, movers 10.1).
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3x_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3z runs/teachers/hgd4c_00400.pt
launch s4a runs/teachers/hgu2c_00300.pt
