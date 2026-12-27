#!/bin/bash
# After s3r and s3s are fully evaluated: pick the base among s3p/s3r/s3s, then a teacher A/B from it with the winning mix
# (split 0.25 if the winner is from s3r, else 0.15; level 0.4, hg 0.15), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3:
#   s3t: teacher hgd4c 400
#   s3u: teacher hgu2c (the checkpoint elements2's LOG.md marks "STUDENT TEACHER: runs/hgu2c/ckpt_...pt"; chatter 0.023/0.024,
#        old_hard 96.3, gen2 88.9, movers_hard ~65, weak mgate_hard). Waits up to 90 min after s3r/s3s for that line; if it never
#        comes, s3u uses hgd2c 500 instead (long-course arm), and the log says so.
cd "$(dirname "$0")/.."
EL=../elements2
while [ ! -e runs/s3r/AFTER_DONE ] || [ ! -e runs/s3s/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s3p s3r s3s 2> runs/queue_s3tu.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s3tu.scores
SPLIT=0.15; case $tag in s3r_*) SPLIT=0.25;; esac
T2=""
for i in $(seq 90); do
  ck=$(grep "STUDENT TEACHER" $EL/LOG.md | grep -o "hgu2c/ckpt_[0-9]*\.pt" | tail -1)
  if [ -n "$ck" ] && [ -f $EL/runs/$ck ]; then
    n=$(basename $ck .pt | sed 's/ckpt_//'); T2=runs/teachers/hgu2c_$n.pt; cp -n $EL/runs/$ck $T2
    echo "hgu2c confirmed: $ck md5 $(md5 -q $T2) $(date)"; break
  fi
  sleep 60
done
if [ -z "$T2" ]; then T2=runs/teachers/hgd2c_00500.pt; echo "hgu2c not confirmed after 90 min: s3u uses hgd2c 500 $(date)"; fi
MIX="pl3_share=0.35 split_share=$SPLIT mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 from $tag split $SPLIT $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3t runs/teachers/hgd4c_00400.pt
launch s3u $T2
