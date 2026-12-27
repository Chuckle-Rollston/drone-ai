#!/bin/bash
# s4d / s4e from s4b last600 (student base), s3z's mix (pl3 0.35, split 0.25, level 0.4, hg 0.15, hp 0.12), 600 iterations, 512 envs,
# 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each. Teacher A/B:
#   s4d: hgd4c 400 (chain teacher, control)
#   s4e: hgm5k 300 (elements2 sliding-gate line, the most general so far: everything2 65.1 vs hgm5d 62.7, mgate_hard 29.8,
#        chatter 0.0285/0.0254, full rule passes; md5 in LOG.md). Can a student pick up sliding gates from a near-general teacher?
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s4b_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s4d runs/teachers/hgd4c_00400.pt
launch s4e runs/teachers/hgm5k_00300.pt
