#!/bin/bash
# After s3n and s3o are fully evaluated (AFTER_DONE): pick the base among s3l/s3n/s3o (scripts/pick_student.py), then a teacher A/B from it,
# same mix for both, 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each:
#   s3p: teacher hgd4c 400 (smoothest all-rounder, chatter 0.024/0.022, 0.844 s/gate)
#   s3q: teacher hgm4c 300 (sliding-gate teacher, mgate_hard 24.6, chatter 0.043/0.041, 0.770 s/gate)
# Mix: s3l's (hg 0.15) with level 0.4 if the winner is from s3o (the level-0.4 arm), else level 0.3.
cd "$(dirname "$0")/.."
while [ ! -e runs/s3n/AFTER_DONE ] || [ ! -e runs/s3o/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s3l s3n s3o 2> runs/queue_s3pq.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s3pq.scores
LEVEL=0.3; case $tag in s3o_*) LEVEL=0.4;; esac
MIX="pl3_share=0.35 split_share=0.15 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=$LEVEL"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 from $tag level $LEVEL $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3p runs/teachers/hgd4c_00400.pt
launch s3q runs/teachers/hgm4c_00300.pt
