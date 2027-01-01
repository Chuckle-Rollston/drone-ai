#!/bin/bash
# Renders on the M1 Pro (coordinator, 25 Dec 03:40: Studio and M1 Max stay on training). Usage:
#   m1pro_media.sh CKPT OUT_FOLDER BASE REPORT INDEX_SUFFIX SET...
# Copies CKPT/BASE/REPORT to ~/drone-ai-remote/elements2, renders under ~/drone-ai-remote/.m1pro_lock (mkdir lock, one heavy job at a
# time), pulls the clips back into OUT_FOLDER here with --ignore-existing (never overwrites), cp -n to the main repo.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
R=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
C=$1; OUT=$2; B=$3; REP=$4; SFX=$5; shift 5
for f in $C $B $REP; do ssh $R "mkdir -p ~/$RD/$(dirname $f)"; rsync -aL $f $R:$RD/$f; done
ssh $R "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; \
  caffeinate -is .venv/bin/python -u scripts/elem_media.py --ckpt $C --base $B --out $OUT --sets $* --index-suffix '$SFX' --report $REP > $OUT.log 2>&1; \
  rmdir ~/drone-ai-remote/.m1pro_lock"
mkdir -p $OUT; rsync -a --ignore-existing $R:$RD/$OUT/ $OUT/; rsync -a $R:$RD/$OUT.log runs/el/ 2>/dev/null
mkdir -p $MAIN/$OUT; cp -n $OUT/* $MAIN/$OUT/ 2>/dev/null
echo "$(date '+%d %H:%M') $OUT from $C ($*) rendered on the M1 Pro" >> runs/el/m1pro_media.log
