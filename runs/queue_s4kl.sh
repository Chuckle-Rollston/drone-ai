#!/bin/bash
# Safety-knob student (owner's request via the coordinator, 27 Dec 2026). After s4i and s4j are fully evaluated: pick the base among
# s4b/s4d/s4i/s4j, then from it, s3z's mix (pl3 0.35, split 0.25, level 0.4, hg 0.15, hp 0.12), 600 iterations, 512 envs, 8 chunks,
# lr 5e-5, mid_start 0.3, after_se.sh each:
#   s4k: --knob, teacher sf1c 600 (safety worktree knob teacher, md5 6d37564d); s drawn per episode as the teacher's EnvCfg
#   s4l: the best non-knob arm: hgm5n 300 if s4i beats s4j, else hgd4c 400 with --seed 2
# Then runs/s4k_knob_eval.sh evaluates s4k's best at s = 0, 0.5 and 1 (full suite, tags s4k-s000/-s050/-s100_bestN).
cd "$(dirname "$0")/.."
while [ ! -e runs/s4i/AFTER_DONE ] || [ ! -e runs/s4j/AFTER_DONE ]; do sleep 60; done
out=$(.venv/bin/python scripts/pick_student.py s4b s4d s4i s4j 2> runs/queue_s4kl.scores) || { echo "pick failed $(date)"; exit 1; }
set -- $out; src=$1; tag=$2
cp -n $src runs/start/$tag.pt
echo "winner $out md5 $(md5 -q runs/start/$tag.pt) $(date)"; cat runs/queue_s4kl.scores
i=$(grep "^s4i_" runs/queue_s4kl.scores | awk '{print $2}' | sort -g | tail -1)
j=$(grep "^s4j_" runs/queue_s4kl.scores | awk '{print $2}' | sort -g | tail -1)
T2=runs/teachers/hgd4c_00400.pt; X2="--seed 2"
awk "BEGIN{exit !($i > $j)}" && { T2=runs/teachers/hgm5n_00300.pt; X2=""; }
echo "s4i best $i, s4j best $j -> s4l teacher $T2 '$X2'"
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="$3" bash runs/train_se.sh $1 runs/start/$tag.pt $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid teacher $2 extra '$3' from $tag $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
}
launch s4k runs/teachers/sf1c_00600.pt "--knob"
launch s4l $T2 "$X2"
nohup bash runs/s4k_knob_eval.sh > runs/s4k_knob_eval.out 2>&1 &
