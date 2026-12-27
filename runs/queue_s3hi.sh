#!/bin/bash
# After s3f and s3g are fully evaluated (AFTER_DONE): pick the better checkpoint (scripts/pick_student.py), then two arms with the new
# teacher hgc1d 500 (elements2; smooth, horizontal gates 81.9 % climb), 600 iterations, 512 envs, 8 chunks, lr 5e-5, after_se.sh each.
# mid_start 0.3 is kept if the winner came from s3f (the mid_start arm), dropped if from s3g.
# 17:45 change: teacher A/B with one variable, same mix (pl3 0.25, split 0.2, mloop 0.1, ldl 0.12, hp 0.05, hg 0.03) for both:
#   s3h: teacher hgc1d 500;  s3i: teacher hgs1 400 (speed-recovered hgc1d: ldl 89.9, hgate climb 83.6, chatter 0.032/0.034)
cd "$(dirname "$0")/.."
while [ ! -e runs/s3f/AFTER_DONE ] || [ ! -e runs/s3g/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s3f s3g 2> runs/queue_s3hi.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out $(date)"; cat runs/queue_s3hi.scores
MID=""; case $tag in s3f_*) MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20";; esac
MIX="pl3_share=0.25 split_share=0.2 mloop_share=0.1 hp_share=0.05"
launch() {
  TRACK_EXTRA="$MIX $2" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/$tag.pt $3 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $3 from $tag mid='$MID' $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3h "ldl_share=0.12 hg_share=0.03" runs/teachers/hgc1d_00500.pt
launch s3i "ldl_share=0.12 hg_share=0.03" runs/teachers/hgs1_00400.pt
