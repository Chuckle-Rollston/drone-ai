#!/bin/bash
# s5b / s5c (28 Dec ~08:50): from s4x last600 (new base, s = 1 pick 0.6495), both --knob --seed 9, s4x's mix (s3z + hg_share 0.3,
# hg_gates 0.6, hg_max 3, hg_climb 0.7), 600 it, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3; differ in teacher only:
# s5b sf3h 400, s5c sf3b 400. (s5d on the M1 Max = s5b + --mem-grad.)
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.3 hg_gates=0.6 hg_max=3 hg_climb=0.7 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 9" bash runs/train_se.sh $1 runs/start/s4x_last600.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid knob teacher $2 seed 9 from s4x_last600 $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
  nohup bash -c "bash runs/knob_eval.sh $1; bash runs/knob_eval_last.sh $1" > runs/$1_knob_eval.out 2>&1 &
}
launch s5b runs/teachers/sf3h_00400.pt
launch s5c runs/teachers/sf3b_00400.pt
