#!/bin/bash
# fs3 driver v3 (24 Dec ~12:30, coordinator): the 800 picks were noise-driven; students restarted from ckpt_01000 as s2x (Studio)
# and s2y (M1 Max). This driver: old_hard + gen2 for fs3a/fs3b 1000 (niced) -> report.md regenerated + supersede note -> waits for
# s2x and s2y -> copies s2y back -> Studio evals of s2x, s2y (+ the start student on the fast set). Log runs/fs3/driver3.log.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
E=runs/fs1/eval_ck.sh
BASE=runs/fs2a/ckpt_00800.pt
MH=charles@Noahs-MacBook-Pro.local
EV=results/fast/eval_fs_studio.jsonl
D=runs/fs3
SF=/Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/student-fast
SR=drone-ai-remote/student_fast
log() { echo "$(date '+%d %H:%M:%S') $*"; }
m1_running() { local r; r=$(ssh -o ConnectTimeout=20 $MH "pgrep -f '$1'" 2>/dev/null) && return 0; ssh -o ConnectTimeout=20 $MH true 2>/dev/null || return 0; return 1; }
NOTE="

**Student teachers superseded (24 Dec 12:25 AEDT).** The automatic picks (fastest with success >= 50 %: fs3a 800, fs3b 800) were
noise-driven: s/gate differs by only 0.002-0.006 between late checkpoints (within seed noise) while success swings by ~15 points,
and 800 was the worst trade-off in both arms (fs3a 800: 58.0 % / 0.777 s/gate, old_hard 79.4 %; fs3b 800: 50.7 % / 0.773,
old_hard 80.3 %). ckpt_01000 is as fast within noise and much safer (fs3a 65.6 % / 0.779; fs3b 61.1 % / 0.781), and a student copies
its teacher's crash habits. s2v / s2w (from the 800s) were stopped and kept as s2v_fs3a800_stopped / s2w_fs3b800_stopped; the
students are s2x (Studio, fs3a ckpt_01000) and s2y (M1 Max, fs3b ckpt_01000). The clips in media/fast_long_v2 show the 800s."
if [ ! -f $D/gen1000.done ]; then
  for c in runs/fs3a/ckpt_01000.pt runs/fs3b/ckpt_01000.pt; do nice bash $E gen $c; done
  .venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --json $D/report.json --md $D/report.md --png $D/speed_vs_success.png
  echo "$NOTE" >> $D/report.md
  echo "$NOTE" > media/fast_long_v2/NOTE_student_teachers.md
  cat $D/report.md >> media/fast_long_v2/NOTE_student_teachers.md
  cp -n media/fast_long_v2/NOTE_student_teachers.md /Users/charlesrollston/Desktop/Python.nosync/drone-ai/media/fast_long_v2/
  touch $D/gen1000.done
  log "old_hard/gen2 for the 1000s done; report.md updated"
fi
if [ ! -f $D/students.done ]; then
  while pgrep -f 'distill.py --name [s]2x ' >/dev/null; do sleep 300; done
  log "s2x finished: $(tail -1 $SF/runs/student_fast_plan/s2x.out)"
  mkdir -p $SF/runs/s2y_remote
  while m1_running 'distill.py --name [s]2y '; do rsync -a --exclude='src' $MH:$SR/runs/s2y/ $SF/runs/s2y_remote/ 2>/dev/null; sleep 600; done
  rsync -a --exclude='src' $MH:$SR/runs/s2y/ $SF/runs/s2y_remote/; rsync -a $MH:$SR/runs/s2y.out $SF/runs/s2y_remote/ 2>/dev/null
  log "s2y finished: $(tail -1 $SF/runs/s2y_remote/s2y.out 2>/dev/null)"
  cd $SF
  .venv/bin/python -u scripts/fast_eval.py runs/start/p1_regular_last.pt --sets fast --seeds 11 12 --out results/student_fast/fast.jsonl
  bash runs/student_fast_plan/eval.sh runs/s2x/best.pt runs/s2y_remote/best.pt
  cd - >/dev/null
  touch $D/students.done
  log "student evaluations done: $SF/results/student_fast/"
fi
log "ALL DONE"
touch $D/ALL_DONE
