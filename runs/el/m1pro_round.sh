#!/bin/bash
# M1 Pro round (25 Dec 2026, coordinator): under ~/drone-ai-remote/.m1pro_lock, hgt5 (runs/hgt5/cmd.sh), then a progress video set of el2c
# 600 for the 26 Dec reel (loop-de-loop, sliding gates, moving + bobbing blocks, hairpins) into media/progress_el2c_600_20261226/
# (pulled back with --ignore-existing, cp -n to main). hgt5's checkpoints are pulled back to runs/hgt5/ every 5 min for the Studio
# evaluation (driver9).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
R=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
log() { echo "$(date '+%d %H:%M:%S') $*" >> runs/el/m1pro_round.log; }
tar cf - dronerl scripts runs/el/train_arm.sh runs/hgt5/cmd.sh runs/el/report_el4.md | ssh $R "cd ~/$RD && tar xf - && mkdir -p runs/hgt5"
ssh $R "test -f ~/$RD/runs/el2c/ckpt_00600.pt" || rsync -a runs/el2c/ckpt_00600.pt $R:$RD/runs/el2c/
log "hgt5 starting on the M1 Pro"
ssh $R "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; bash runs/hgt5/cmd.sh > runs/hgt5/train.log 2>&1; rmdir ~/drone-ai-remote/.m1pro_lock" &
SP=$!
while kill -0 $SP 2>/dev/null; do
  rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $R:$RD/runs/hgt5/ runs/hgt5/
  sleep 300
done
rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $R:$RD/runs/hgt5/ runs/hgt5/
log "hgt5 finished: $(ls runs/hgt5 | grep -c ckpt) checkpoints"
OUT=media/progress_el2c_600_20261226
bash runs/el/m1pro_media.sh runs/el2c/ckpt_00600.pt $OUT runs/el1a/ckpt_01200.pt runs/el/report_el4.md "" ldl mgate movers hairpin && log "progress clips in $OUT"
touch runs/el/M1PRO_ROUND_DONE
