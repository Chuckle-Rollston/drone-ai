#!/bin/bash
# M1 Max (~/drone-ai-remote/student_mem), 28 Dec 2026 ~00:10. s4z: still-frame memory trained WITH gradients through the old frames
# (distill --mem-grad, commit 5090785): s4t last600 + sf3b 400, --knob --seed 7, s4w's mix (s3z + long_share 0.4), 600 it, 512 envs,
# 8 chunks, lr 5e-5, mid_start 0.3. Comparison: s4w (same mix, detached memory, from s4o) and s4t (base); Studio blank ablation.
cd "$(dirname "$0")/.."
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4 long_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=${CHUNKS:-8} EXTRA="--knob --seed 7 --mem-grad" bash runs/train_se.sh s4z runs/start/s4t_last600.pt runs/teachers/sf3b_00400.pt 600 5e-5 ${ENVS:-512}
