#!/bin/bash
# videos.sh: last stage of the overnight driver. Clips of the final checkpoint (and the base beside it) on fast-set courses into
# media/fast_long/ (new folder; never overwrites), README with the stats, cp -n into the main repo's media/fast_long/.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
BASE=runs/fs_base/dv1c_00400.pt
F=$(cat runs/fs1/FINAL)
T=$(echo $F | sed 's|runs/||; s|/ckpt_0*|_it|; s|\.pt$||')
mkdir -p media/fast_long
.venv/bin/python -u scripts/fast_media.py --final $F --base $BASE --out media/fast_long --tag $T --n 3
W=$(cat runs/fs1/W1)
{
  echo "# Fast teacher on long courses with a power loop and a split-S (overnight 23-24 Dec 2026)"
  echo
  echo "Final: \`$F\` (tag $T). Base: dv1c ckpt_00400. Phase-1 winner: \`$W\`. Course set: results/fast/fast.pt (1024 courses, each"
  echo "with a three-gate power loop AND a split-S, dense obstacles, 7-15 gates). All numbers on the Mac Studio, seeds 11/12;"
  echo "old_hard / gen2 2000 episodes per seed. Element time: from passing gate x to x+2 (pl3), U to L (split-S), completed elements."
  echo "Rule: the fastest checkpoint (fast-set s per gate) whose fast-set and old_hard success stay within 5 points of the base."
  echo
  .venv/bin/python scripts/fast_readme.py --base $BASE --ckpts $W $F --clips media/fast_long/clips.jsonl
} > media/fast_long/README.md.new
[ -f media/fast_long/README.md ] && mv media/fast_long/README.md.new media/fast_long/README_$(date +%H%M).md || mv media/fast_long/README.md.new media/fast_long/README.md
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai/media/fast_long
mkdir -p $MAIN
cp -n media/fast_long/* $MAIN/
echo "videos done: $(ls media/fast_long | wc -l) files"
