#!/bin/bash
# After s4k (knob, sf1c 600) and s4l (hgd4c seed 2) are evaluated, including s4k's fixed-knob suites (KNOB_DONE): pick the base among
# s4b / s4l and s4k at s = 0.5 or 1 (coordinator's rule: a knob checkpoint becomes the base only if its pick score at s = 0.5 or 1 is at
# least the base's). Then two knob students from the base, s3z's mix, 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3,
# after_se.sh + knob_eval.sh each:
#   s4m: --knob, teacher sf3b 400 (sf1c continuation, same hgd4c lineage; md5 e5b6fbc1)
#   s4n: --knob, teacher sf1c 600 (s4k continued, if s4k is the base)
cd "$(dirname "$0")/.."
until [ -e runs/s4k/AFTER_DONE ] && [ -e runs/s4l/AFTER_DONE ] && [ -e runs/s4k/KNOB_DONE ]; do sleep 60; done
.venv/bin/python scripts/pick_student.py s4b s4l s4k-s050 s4k-s100 > runs/queue_s4mn.pick 2> runs/queue_s4mn.scores || { echo "pick failed $(date)"; exit 1; }
.venv/bin/python scripts/pick_student.py s4k >> runs/queue_s4mn.scores 2>&1   # s4k with s drawn per episode, for the record only
set -- $(cat runs/queue_s4mn.pick); src=$1; tag=$2
case $tag in s4k-s*) src=runs/s4k/best.pt; tag=s4k_best$(echo $tag | sed 's/.*_best//');; esac
cp -n $src runs/start/$tag.pt
echo "winner $(cat runs/queue_s4mn.pick) -> start runs/start/$tag.pt md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s4mn.scores
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob" bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid knob teacher $2 from $tag $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
  nohup bash runs/knob_eval.sh $1 > runs/$1_knob_eval.out 2>&1 &
}
launch s4m runs/teachers/sf3b_00400.pt
launch s4n runs/teachers/sf1c_00600.pt
