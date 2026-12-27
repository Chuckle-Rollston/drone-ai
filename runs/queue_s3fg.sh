#!/bin/bash
# s3f / s3g from s3d last800 (new student base), teacher ct3b 300, 600 iterations, 512 envs, 8 chunks, lr 5e-5.
# Both: pl3_share 0.25 (was 0.12), split 0.2, mloop 0.1, ldl 0.12, hp 0.05, hg 0.03; distill.py gate-counter fix for in-flight resets.
# s3f adds mid_start 0.3 (in-flight starts anywhere along a leg, so late parts of ldl/mloop get trained); s3g is the control.
cd "$(dirname "$0")/.."
MIX="pl3_share=0.25 split_share=0.2 mloop_share=0.1 hp_share=0.05 ldl_share=0.12 hg_share=0.03"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$2" CHUNKS=8 bash runs/train_se.sh $1 runs/start/s3d_last800.pt runs/teachers/ct3b_00300.pt 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3f "mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch s3g ""
