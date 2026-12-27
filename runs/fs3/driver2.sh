#!/bin/bash
# fs3 driver v2 (replaces driver.sh, coordinator 24 Dec ~09:30: the owner already asked for the students; launch them automatically).
# Order (Studio): wait fs3a -> fast-set evals of fs3a (fs3b checkpoints are evaluated as they arrive) -> fs3a pick -> s2v STARTS on the
# Studio -> finish fs3b evals (niced, alongside s2v) -> fs3b pick -> s2w STARTS on the M1 Max -> old_hard/gen2 for the picks, report,
# 3-way clips (all niced, after s2v has started) -> wait for both students -> Studio evals of both (+ the start student on the fast set).
# Student teacher per arm: fastest checkpoint with fast-set success >= 50 %; fs3b falls back to its highest-success checkpoint from
# iteration 700 on (scripts/fs3_report.py --stage student; the rule used is written to report.md). Stages leave .done markers.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
E=runs/fs1/eval_ck.sh
BASE=runs/fs2a/ckpt_00800.pt
MH=charles@Noahs-MacBook-Pro.local
RD=drone-ai-remote/fast
EV=results/fast/eval_fs_studio.jsonl
D=runs/fs3
SF=/Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/student-fast
log() { echo "$(date '+%d %H:%M:%S') $*"; }
done_fast() { grep -q "\"checkpoint\": \"$1\", \"set\": \"fast\", \"seed\": $2," $EV 2>/dev/null; }
fast() { for s in 11 12; do done_fast $1 $s || nice bash $E fast $1 $s; done; }
pull() { rsync -a --include='ckpt_*.pt' --include='last.pt' --include='best.pt' --include='metrics.jsonl' --exclude='*' $MH:$RD/runs/fs3b/ runs/fs3b/ 2>/dev/null; rsync -a $MH:$RD/runs/fs3b.log runs/fs3b/train.log 2>/dev/null; }
m1_running() { local r; r=$(ssh -o ConnectTimeout=20 $MH "pgrep -f '$1'" 2>/dev/null) && return 0; ssh -o ConnectTimeout=20 $MH true 2>/dev/null || return 0; return 1; }  # unreachable counts as running
evalb_some() { for c in $(ls runs/fs3b/ckpt_*.pt 2>/dev/null | sort); do [ -n "$(find $c -mmin +3)" ] && fast $c; done; }
pick() { .venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --stage student --arm $1; }
mkdir -p runs/fs3b
# 1. fs3a evaluations (fs3b checkpoints in between)
if [ ! -f $D/evala.done ]; then
  while pgrep -f 'train.py --name [f]s3a ' >/dev/null; do pull; evalb_some; sleep 60; done
  log "fs3a finished; evaluating"
  for c in $(ls runs/fs3a/ckpt_*.pt | sort); do fast $c; done
  touch $D/evala.done
fi
# 2. fs3a pick -> s2v on the Studio
if [ ! -f $D/s2v.started ]; then
  PA=$(pick fs3a); log "fs3a pick for the student: $PA"
  echo $PA > $D/PICK_A
  ( cd $SF && bash runs/student_fast_plan/launch.sh studio $PWD/../tilt2/$PA ) && touch $D/s2v.started
  log "s2v launched (Studio) with teacher $PA"
fi
# 3. fs3b: evaluations while it trains, then the rest; pick -> s2w on the M1 Max
if [ ! -f $D/evalb.done ]; then
  while m1_running 'train.py --name [f]s3b '; do pull; evalb_some; sleep 300; done
  pull
  log "fs3b finished; evaluating"
  for c in $(ls runs/fs3b/ckpt_*.pt | sort); do fast $c; done
  touch $D/evalb.done
fi
if [ ! -f $D/s2w.started ]; then
  PB=$(pick fs3b); log "fs3b pick for the student: $PB"
  echo $PB > $D/PICK_B
  ( cd $SF && bash runs/student_fast_plan/launch.sh m1max $(basename $PB) ) && touch $D/s2w.started
  log "s2w launched (M1 Max) with teacher $PB"
fi
# 4. report (gen evals for the picks), niced
if [ ! -f $D/report.done ]; then
  for c in $(.venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --stage picks); do nice bash $E gen $c; done
  .venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --json $D/report.json --md $D/report.md --png $D/speed_vs_success.png
  log "report written"
  touch $D/report.done
fi
# 5. 3-way clips, niced (the student teachers' checkpoints)
if [ ! -f $D/videos.done ]; then
  PA=$(cat $D/PICK_A); PB=$(cat $D/PICK_B)
  ta=$(echo $PA | sed 's|runs/||; s|/ckpt_0*|_it|; s|\.pt$||'); tb=$(echo $PB | sed 's|runs/||; s|/ckpt_0*|_it|; s|\.pt$||')
  log "videos: $PA $PB"
  mkdir -p media/fast_long_v2
  nice .venv/bin/python -u scripts/fast_media3.py --ckpts $BASE $PA $PB --tags fs2a_it800 $ta $tb --out media/fast_long_v2 --n 3
  cp -n $D/speed_vs_success.png media/fast_long_v2/speed_vs_success.png 2>/dev/null
  {
    echo "# Speed teachers fs3a (fast but safe) and fs3b (speed over everything), 24 Dec 2026"
    echo
    echo "Both fine-tuned from fs2a ckpt_00800 on the fs2 course mix, 1000 iterations (commit 5d57aed; runs/fs3/arms.sh)."
    echo "fs3a: gate-time bonus 60, lap-speed success bonus 50 (per gate, 0 at 1.0 s/gate), near-miss cost 0.5 below 0.3 m, crash 30."
    echo "fs3b: gate-time bonus 120, lap-speed success bonus 150, crash 5, smoothness 1/10, no body-rate cost."
    echo "Success rule (all gates, then 0.5 s later slow and above 0.5 m) unchanged. Clips: left fs2a 800, middle $ta, right $tb"
    echo "(the checkpoints the students learn from). All numbers on the Mac Studio, fast set seeds 11/12."
    echo
    cat $D/report.md
    echo
    echo "![speed vs success](speed_vs_success.png)"
    echo
    echo "Clips:"
    for f in $(ls media/fast_long_v2/*.mp4); do echo "- \`$(basename $f)\`"; done
  } > media/fast_long_v2/README.md.new
  [ -f media/fast_long_v2/README.md ] && mv media/fast_long_v2/README.md.new media/fast_long_v2/README_$(date +%H%M).md || mv media/fast_long_v2/README.md.new media/fast_long_v2/README.md
  MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai/media/fast_long_v2
  mkdir -p $MAIN
  cp -n media/fast_long_v2/* $MAIN/
  touch $D/videos.done
  log "teacher stage done (report + clips)"
  touch $D/TEACHERS_DONE
fi
# 6. students: wait, copy s2w back, evaluate both on the Studio
if [ ! -f $D/students.done ]; then
  while pgrep -f 'distill.py --name [s]2v ' >/dev/null; do sleep 300; done
  log "s2v finished: $(tail -1 $SF/runs/student_fast_plan/s2v.out)"
  SR=drone-ai-remote/student_fast
  mkdir -p $SF/runs/s2w_remote
  while m1_running 'distill.py --name [s]2w '; do rsync -a --exclude='src' $MH:$SR/runs/s2w/ $SF/runs/s2w_remote/ 2>/dev/null; sleep 600; done
  rsync -a --exclude='src' $MH:$SR/runs/s2w/ $SF/runs/s2w_remote/; rsync -a $MH:$SR/runs/s2w.out $SF/runs/s2w_remote/ 2>/dev/null
  log "s2w finished: $(tail -1 $SF/runs/s2w_remote/s2w.out 2>/dev/null)"
  cd $SF
  .venv/bin/python -u scripts/fast_eval.py runs/start/p1_regular_last.pt --sets fast --seeds 11 12 --out results/student_fast/fast.jsonl
  bash runs/student_fast_plan/eval.sh runs/s2v/best.pt runs/s2w_remote/best.pt
  cd - >/dev/null
  touch $D/students.done
  log "student evaluations done: $SF/results/student_fast/"
fi
log "ALL DONE"
touch $D/ALL_DONE
