#!/bin/bash
# M1 Max (~/drone-ai-remote/student_mem), 27 Dec 2026 ~20:20. Still-frame memory test.
# 1) Ablation: s4o last600 at s=1 with and without its old still frames (--blank), same machine, seeds 11/12.
# 2) s4w: s4o last600 + sf3b 400, --knob --seed 5, s3z mix with longer tracks raised (long_share 0.15 -> 0.4: 15-20 gate
#    flights where 10 s old frames exist), else as s4t (control on the Studio: same start/teacher, seed 3, long_share 0.15).
cd "$(dirname "$0")/.."
P=.venv/bin/python; SETS=two,long,gen2,everything2,level_nopole
for b in "" "--blank"; do
  caffeinate -is $P -u scripts/student_el_eval.py runs/start/s4o_last600.pt --suite full --safety 1 $b --only $SETS \
    --tag s4o-s100_last600 --out-dir results/student_el_mem
done
echo "ABLATION_DONE $(date)"
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4 long_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 5" bash runs/train_se.sh s4w runs/start/s4o_last600.pt runs/teachers/sf3b_00400.pt 600 5e-5 512
