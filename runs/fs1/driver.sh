#!/bin/bash
# Overnight driver (Studio): runs the stages in order; each stage is its own file, read only when it starts (so later stages can
# still be edited while earlier ones run). Log: runs/fs1/driver.log.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
for s in p1wait p1eval p2 p2eval videos; do
  [ -f runs/fs1/$s.done ] && continue
  [ -f runs/fs1/$s.sh ] || { echo "$(date '+%d %H:%M:%S') no stage $s, stopping"; break; }
  echo "$(date '+%d %H:%M:%S') === stage $s"
  bash runs/fs1/$s.sh && touch runs/fs1/$s.done || { echo "$(date '+%d %H:%M:%S') stage $s FAILED"; break; }
done
