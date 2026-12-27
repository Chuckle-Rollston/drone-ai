#!/bin/bash
# Studio evaluations for the fs runs (one machine for every comparison).
#   bash runs/fs1/eval_ck.sh fast CKPT "SEEDS"      -> results/fast/eval_fs_studio.jsonl
#   bash runs/fs1/eval_ck.sh gen CKPT               -> results/gen/fs_studio_<tag>.json (old_hard + gen2, 2000 episodes, seeds 11/12)
#   bash runs/fs1/eval_ck.sh sets CKPT              -> split + pl3 sets via fast_eval.py (seeds 11/12), same jsonl
cd "$(dirname "$0")/../.."
P=.venv/bin/python
K=$1; C=$2
T=$(echo $C | sed 's|runs/||; s|/|_|g; s|\.pt$||')
case $K in
  fast) $P -u scripts/fast_eval.py $C --sets fast --seeds ${3:-11 12} --out results/fast/eval_fs_studio.jsonl ;;
  gen)  [ -f results/gen/fs_studio_$T.json ] || $P -u scripts/gen_suite.py $C --only old_hard,gen2 --out results/gen/fs_studio_$T.json ;;
  sets) $P -u scripts/fast_eval.py $C --sets split pl3 --seeds 11 12 --out results/fast/eval_fs_studio.jsonl ;;
esac
