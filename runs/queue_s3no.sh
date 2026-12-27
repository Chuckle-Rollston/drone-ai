#!/bin/bash
# s3n / s3o from s3l best600 (student base, md5 bb4dfe5c), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each.
# s3n: teacher hgd2c 500, s3l's mix (hg 0.15, level 0.3)  -> hgd2c's long-course/level gains on the hg 0.15 base.
# s3o: teacher hgd1c 500, level 0.3 -> 0.4, hg 0.15        -> does more level practice win back level no-pole (65.5) without losing hgate?
cd "$(dirname "$0")/.."
BASE="pl3_share=0.35 split_share=0.15 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$BASE $3" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3l_best600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 extra '$3' $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3n runs/teachers/hgd2c_00500.pt "level_share=0.3"
launch s3o runs/teachers/hgd1c_00500.pt "level_share=0.4"
