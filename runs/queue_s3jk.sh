#!/bin/bash
# s3j / s3k from s3h best600 (new student base), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each.
# Mix: pl3 0.35 (was 0.25), split 0.15 (0.2), ldl 0.15 (0.12), hg 0.08 (0.03), level 0.3 (0.15), mloop 0.1, hp 0.05
# (sampled: pl3 ~26%, ldl ~7%, hgate ~3%, level ~26%, any element ~42%, plain ~35%).  Teacher A/B: s3j hgc1d 500, s3k hgd1c 500.
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.15 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.08 level_share=0.3"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3h_best600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3j runs/teachers/hgc1d_00500.pt
launch s3k runs/teachers/hgd1c_00500.pt
