#!/bin/bash
# After s4m and s4o (knob students, sf3b) are fully evaluated, including fixed-knob suites on best and last600: pick the base among s4b
# and the knob students scored at s = 0.5 and s = 1 (s4k, s4m, s4o; best and last600), then two knob students from it that differ in
# teacher only (coordinator, 27 Dec), both --seed 3 (no deterministic duplicate of an earlier run, e.g. s4o = s4k last600 + sf3b seed 0):
#   s4p: --knob, teacher sf4c 600 (sliding-gate knob teacher in the hgd4c -> sf1c lineage; md5 393f3226)
#   s4q: --knob, teacher = the better of sf3b 400 (s4m) and sf1c 600 (s4k), both from s4b: best fixed-knob (0.5 or 1) pick score per run
# s3z's mix, 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh + knob_eval.sh (+ last600 fixed-knob suites) each.
cd "$(dirname "$0")/.."
until [ -e runs/s4m/KNOB_LAST_DONE ] && [ -e runs/s4o/KNOB_LAST_DONE ]; do sleep 60; done
P=.venv/bin/python
$P scripts/pick_student.py s4b s4k-s050 s4k-s100 s4m-s050 s4m-s100 s4o-s050 s4o-s100 > runs/queue_s4pq.pick 2> runs/queue_s4pq.scores || { echo "pick failed $(date)"; exit 1; }
set -- $(cat runs/queue_s4pq.pick); tag=$2
run=${tag%%_*}; run=${run%%-s*}; kind=$(echo $tag | sed -E 's/.*_(best|last)[0-9]+$/\1/'); it=$(echo $tag | sed -E 's/.*_(best|last)//')
src=runs/$run/$kind.pt; start=${run}_$kind$it
cp -n $src runs/start/$start.pt
echo "winner $(cat runs/queue_s4pq.pick) -> runs/start/$start.pt md5 $(md5 -q runs/start/$start.pt) $(date)"; cat runs/queue_s4pq.scores
k=$(grep -E "^s4k-s(050|100)_" runs/queue_s4pq.scores | awk '{print $2}' | sort -g | tail -1)
m=$(grep -E "^s4m-s(050|100)_" runs/queue_s4pq.scores | awk '{print $2}' | sort -g | tail -1)
TB=runs/teachers/sf1c_00600.pt; awk "BEGIN{exit !($m > $k)}" && TB=runs/teachers/sf3b_00400.pt
echo "sf1c (s4k) best $k, sf3b (s4m) best $m -> s4q teacher $TB"
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 3" bash runs/train_se.sh $1 runs/start/$start.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid knob teacher $2 seed 3 from $start $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
  nohup bash -c "bash runs/knob_eval.sh $1; bash runs/knob_eval_last.sh $1" > runs/$1_knob_eval.out 2>&1 &
}
launch s4p runs/teachers/sf4c_00600.pt
launch s4q $TB
