#!/bin/bash
# After s3t and s3u are fully evaluated: pick the base among s3r/s3t/s3u, then (coordinator, 26 Dec) a teacher A/B from it:
#   s3v: the winner's teacher (hgu2c 300 if the winner is from s3u, else hgd4c 400)
#   s3w: hgm5d 300 (elements2 smooth sliding-gate teacher: mgate_hard 25.9, chatter 0.030/0.027, mloop 99.6, hairpin 93.1,
#        everything2 62.7; md5 aae53a61; no STUDENT TEACHER line expected)
# Mix: s3r's (split 0.25, level 0.4, hg 0.15, pl3 0.35); pl3 raised to 0.45 in both arms if the winner's power-loop element is below
# 42.0 (power loop slid 43.4 (s3p) -> 41.2 (s3r)). 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each.
cd "$(dirname "$0")/.."
while [ ! -e runs/s3t/AFTER_DONE ] || [ ! -e runs/s3u/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s3r s3t s3u 2> runs/queue_s3vw.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s3vw.scores
T1=runs/teachers/hgd4c_00400.pt; case $tag in s3u_*) T1=runs/teachers/hgu2c_00300.pt;; esac
run=${tag%%_*}; [ $run = s3r ] && cmp=runs/s3t/compare.md || cmp=runs/$run/compare.md
pl3=$(grep "^| $tag " $cmp | head -1 | awk -F'|' '{gsub(/ /,"",$10); print $10}')
PL3=0.35; awk "BEGIN{exit !($pl3 < 42.0)}" && PL3=0.45
echo "winner pl3 element $pl3 -> pl3_share $PL3; arm 1 teacher $T1"
MIX="pl3_share=$PL3 split_share=0.25 mloop_share=0.1 hp_share=0.05 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 from $tag pl3 $PL3 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s3v $T1
launch s3w runs/teachers/hgm5d_00300.pt
