#!/bin/bash
# M1 Max (~/drone-ai-remote/student_mem), 28 Dec ~08:50. s5d = s5b with --mem-grad: s4x last600 + sf3h 400, --knob --seed 9, s4x's mix.
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.3 hg_gates=0.6 hg_max=3 hg_climb=0.7 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 9 --mem-grad" bash runs/train_se.sh s5d runs/start/s4x_last600.pt runs/teachers/sf3h_00400.pt 600 5e-5 512
