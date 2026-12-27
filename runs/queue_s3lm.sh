#!/bin/bash
# s3l / s3m from s3k last600 (new student base, md5 a22cba99), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each.
# Mix as s3j/s3k but horizontal gates hg 0.08 -> 0.15 (level kept at 0.3), to recover hgate2 pass without losing level.
# Teacher A/B, same mix: s3l hgd1c 500 (s3k's teacher), s3m hgd2c 500 (elements2 consolidation, smoother/slower; md5 3dd9b3fa).
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.15 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=0.3"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3k_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3l runs/teachers/hgd1c_00500.pt
launch s3m runs/teachers/hgd2c_00500.pt
