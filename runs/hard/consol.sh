#!/bin/bash
# Consolidation if the hard-course pick fails the pass rule (24 Dec 2026). Waits for hd1a's 1200 evaluation; if hd1a's best
# (runs/hard/FINAL_hd1a) FAILED, fine-tunes hd1c on the Studio from that pick with more ordinary courses and lower element shares (old_share 0.6, mloop 0.12,
# hp 0.1, long 0.15; pl3/split/dive as before), 600 iterations, lr 1.5e-4 decaying from 100, std 0.12 -> 0.08, no ramp (as fs2a /
# sp1e). Then Studio evals of 200/400/600 (hard, fast, split, pl3; seeds 11/12; old_hard + gen2 for all; element sets at 600), report
# with hd1a/hd1b/hd1c -> runs/hard/report2.md, FINAL2; clips of the new final if it differs (media/hard_courses/, new names).
# Markers: consol.started, evals/hd1c_<it>.done, report2.done, videos2.done, CONSOL_DONE (or CONSOL_SKIPPED when the pick passed).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
D=runs/hard; PY=.venv/bin/python; EV=results/hard/eval_studio.jsonl; BASE=runs/fs3a/ckpt_01000.pt
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
log() { echo "$(date '+%d %H:%M:%S') consol: $*"; }
# start as soon as hd1a is evaluated (the Studio is idle while hd1b trains on the M1 Max): pick among hd1a's checkpoints
while [ ! -f $D/evals/hd1a_1200.done ]; do sleep 300; done
$PY scripts/hard_report.py --evals $EV --base $BASE --runs hd1a --json $D/report_hd1a.json --md $D/report_hd1a.md > /dev/null
$PY -c "import json; d=json.load(open('$D/report_hd1a.json')); open('$D/FINAL_hd1a','w').write(f\"{d['final']} {d['status']}\n\")"
read F S < $D/FINAL_hd1a
if [ "$S" != "FAILED" ]; then log "pick $F passed; no consolidation"; touch $D/CONSOL_SKIPPED; exit 0; fi
if [ ! -f $D/consol.started ]; then
  while pgrep -f 'train.py --name [h]d1a ' >/dev/null; do sleep 120; done
  mkdir -p runs/hd1c
  OLD=0.6 ITERS=600 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 HARD_RAMP=0 WARM=0 \
    nohup bash $D/train_arm.sh hd1c $F 143 mps 0.12 0.1 0.15 > runs/hd1c/train.log 2>&1 &
  echo $! > $D/consol.pid; touch $D/consol.started
  log "hd1c started from $F (PID $(cat $D/consol.pid))"
fi
for it in 200 400 600; do
  c=runs/hd1c/ckpt_$(printf %05d $it).pt
  [ -f $D/evals/hd1c_$it.done ] && continue
  while [ ! -f $c ]; do
    pgrep -f 'train.py --name [h]d1c ' >/dev/null || { [ -f $c ] || { log "hd1c stopped before $c"; break 2; }; }
    sleep 120
  done
  sleep 30
  # one evaluation at a time on the Studio: wait while the main driver evaluates
  while pgrep -f 'hard_eval.py runs/hd1[ab]' >/dev/null || pgrep -f 'gen_suite.py runs/hd1[ab]' >/dev/null; do sleep 60; done
  log "evaluating $c"
  nice $PY -u scripts/hard_eval.py $c --sets hard fast split pl3 --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  nice bash runs/fs1/eval_ck.sh gen $c >> $D/evals.log 2>&1
  [ $it = 600 ] && nice $PY -u scripts/hard_eval.py $c --sets mloop hairpin moving long --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  touch $D/evals/hd1c_$it.done; log "done $c"
done
while [ ! -f $D/ALL_DONE ]; do sleep 300; done
$PY scripts/hard_report.py --evals $EV --base $BASE --runs hd1a hd1b hd1c --json $D/report2.json --md $D/report2.md > /dev/null
$PY -c "import json; d=json.load(open('$D/report2.json')); open('$D/FINAL2','w').write(f\"{d['final']} {d['status']}\n\")"
touch $D/report2.done; log "report2: $(cat $D/FINAL2)"
read F2 S2 < $D/FINAL2
if [ "$F2" != "$F" ] && [ ! -f $D/videos2.done ]; then
  T=$(echo $F2 | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
  nice $PY -u scripts/hard_media.py --ckpt $F2 --tag $T --out media/hard_courses >> $D/videos.log 2>&1
  cp $D/report2.md media/hard_courses/report2_${T}.md
  cp -n media/hard_courses/* $MAIN/media/hard_courses/ 2>/dev/null   # README.md stays as first copied; report2_*.md holds the new numbers
  touch $D/videos2.done; log "videos of $F2 in media/hard_courses"
fi
touch $D/CONSOL_DONE; log "done"
