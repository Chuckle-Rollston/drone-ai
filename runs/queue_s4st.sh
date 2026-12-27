#!/bin/bash
# s4s / s4t (replace s4p / s4q, 27 Dec ~14:15): two knob students from s4o last600 (the base with all rows counted: s = 1 pick 0.6259),
# differing in teacher only, both --seed 3: s4s sf4c 600 (sliding-gate knob teacher), s4t sf3b 400 (beat sf1c: 0.6197 vs 0.6186).
# s3z's mix, 600 iterations, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3, after_se.sh + knob_eval.sh + knob_eval_last.sh each.
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 3" bash runs/train_se.sh $1 runs/start/s4o_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid knob teacher $2 seed 3 from s4o_last600 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
  nohup bash -c "bash runs/knob_eval.sh $1; bash runs/knob_eval_last.sh $1" > runs/$1_knob_eval.out 2>&1 &
}
launch s4s runs/teachers/sf4c_00600.pt
launch s4t runs/teachers/sf3b_00400.pt
