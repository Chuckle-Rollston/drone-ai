#!/bin/bash
# After s4f and s4g are fully evaluated: pick the base among s4b/s4d/s4f/s4g, then a teacher A/B from it with s3z's mix (pl3 0.35,
# split 0.25, level 0.4, hg 0.15, hp 0.12), 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh each:
#   s4h: the better of hgd4c 400 (s4f) and hgm5l 300 (s4g), by each run's best pick score
#   s4i: hgm5n 300 (coordinator, 27 Dec: full target met; everything2 66.7, mgate_hard 31.4, chatter 0.027/0.024; md5 in LOG.md)
cd "$(dirname "$0")/.."
while [ ! -e runs/s4f/AFTER_DONE ] || [ ! -e runs/s4g/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s4b s4d s4f s4g 2> runs/queue_s4hi.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s4hi.scores
f=$(grep "^s4f_" runs/queue_s4hi.scores | awk '{print $2}' | sort -g | tail -1)
g=$(grep "^s4g_" runs/queue_s4hi.scores | awk '{print $2}' | sort -g | tail -1)
T1=runs/teachers/hgd4c_00400.pt; awk "BEGIN{exit !($g > $f)}" && T1=runs/teachers/hgm5l_00300.pt
echo "s4f best $f, s4g best $g -> arm 1 teacher $T1"
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 from $tag $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s4h $T1
launch s4i runs/teachers/hgm5n_00300.pt
