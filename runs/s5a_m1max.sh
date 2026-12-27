#!/bin/bash
# M1 Max (~/drone-ai-remote/student_mem), 28 Dec 2026 ~01:50. s5a: plain continuation of the base s4u best600 (= last600) with sf3b 400,
# --knob --seed 8, standard s3z mix, 600 it, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3. Evaluated on the Studio (s5a_sync.sh).
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 8" bash runs/train_se.sh s5a runs/start/s4u_best600.pt runs/teachers/sf3b_00400.pt 600 5e-5 512
