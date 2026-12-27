#!/bin/bash
# New-element teachers, unattended driver (24-25 Dec 2026). All comparisons on the Studio.
# - copies el1b's checkpoints back from the M1 Max (every 5 min while it runs)
# - evaluates el1a / el1b at 300 / 600 / 900 / 1200: element sets (ldl hgate movers mgate everything, seeds 11/12) -> results/elements/eval_studio.jsonl;
#   from 900 also old_hard + gen2 (gen_suite, 2000 episodes, seeds 11/12) -> results/gen/el_studio_<tag>.json, and the hard sets (hard mloop hairpin)
# - report (scripts/elem_report.py) -> runs/el/report.md / report.json / FINAL ("<ckpt> PASSED|FAILED")
# - if the pick FAILED: consolidation el1c on the Studio from it (old_share 0.6, element shares x0.6, 600 it, lr 1.5e-4 decaying from 100,
#   std 0.12 -> 0.08, no ramp), evaluated at 200/400/600, report2 -> FINAL2
# - clips of the final teacher -> media/elements_<run>_<date>/ (scripts/elem_media.py), cp -n into the main repo
# Markers in runs/el/: evals/<run>_<it>.done, report.done, consol.started, report2.done, videos.done, ALL_DONE. Log runs/el/driver.log.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio.jsonl; BASE=runs/el_base/hd1a_ckpt_01200.pt
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements
mkdir -p $D/evals runs/el1b
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver.log; }
sync_b() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='best.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $R:$RD/runs/el1b/ runs/el1b/ 2>/dev/null; }
b_running() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name el1b|el1b/launch.sh" >/dev/null' 2>/dev/null; }
eval_ck() {  # run it
  local run=$1 it=$2 c=runs/$1/ckpt_$(printf %05d $2).pt tag=$1_ckpt_$(printf %05d $2)
  [ -f $D/evals/${run}_$it.done ] && return 0
  [ -f $c ] || return 1
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets ldl hgate movers mgate everything --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  if [ $it -ge 900 ] || [ "$run" = el1c ]; then
    [ -f results/gen/el_studio_$tag.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_$tag.json >> $D/evals.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  fi
  touch $D/evals/${run}_$it.done; log "done $c"
}
log "driver started (PID $$)"
# base: hard sets for the base on this machine (element sets + gen already there or running)
# (re-measured on the perf-merged code, same machine, as the runs: coordinator 24 Dec)
[ -f $D/evals/base.done ] || { nice $PY -u scripts/elem_eval.py $BASE --sets ldl hgate movers mgate everything hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  nice $PY -u scripts/gen_suite.py $BASE --only old_hard,gen2 --out results/gen/el_studio_el_base_hd1a_ckpt_01200.json >> $D/evals.log 2>&1; touch $D/evals/base.done; log "base evaluated"; }
# main loop: until both runs are trained and evaluated
while true; do
  b_running && sync_b
  pend=0
  for run in el1a el1b; do
    for it in 300 600 900 1200; do
      eval_ck $run $it || pend=1
    done
  done
  if [ $pend = 0 ]; then break; fi
  # el1b never started or died early: do not wait for it forever
  if ! b_running && [ ! -f runs/el1b/ckpt_01200.pt ] && [ -f $D/evals/el1a_1200.done ]; then sync_b; [ -f runs/el1b/ckpt_01200.pt ] || { log "el1b incomplete; report without it"; break; }; fi
  sleep 300
done
$PY scripts/elem_report.py --evals $EV --base $BASE --runs el1a el1b --json $D/report.json --md $D/report.md >> $D/driver.log 2>&1
$PY -c "import json; d=json.load(open('$D/report.json')); open('$D/FINAL','w').write(f\"{d['final']} {d['status']}\n\")"
touch $D/report.done; log "report: $(cat $D/FINAL)"
read F S < $D/FINAL
if [ "$S" = "FAILED" ] && [ ! -f $D/consol.started ]; then
  while pgrep -f 'train.py --name el1a ' >/dev/null; do sleep 120; done
  mkdir -p runs/el1c
  OLD=0.6 ITERS=600 DECAY=100 LRMAX=1.5e-4 RESET=0.12 FSTD=0.08 ELEM_RAMP=0 WARM=0 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 \
    nohup bash $D/train_arm.sh el1c $F 153 mps 0.2 0.15 0.2 0.2 0.1 > runs/el1c/train.log 2>&1 &
  echo $! > $D/consol.pid; touch $D/consol.started; log "el1c started from $F (PID $(cat $D/consol.pid))"
  for it in 200 400 600; do
    c=runs/el1c/ckpt_$(printf %05d $it).pt
    while [ ! -f $c ]; do pgrep -f 'train.py --name el1c ' >/dev/null || [ -f $c ] || { log "el1c stopped before $c"; break 2; }; sleep 120; done
    sleep 30; eval_ck el1c $it
  done
  $PY scripts/elem_report.py --evals $EV --base $BASE --runs el1a el1b el1c --json $D/report2.json --md $D/report2.md >> $D/driver.log 2>&1
  $PY -c "import json; d=json.load(open('$D/report2.json')); open('$D/FINAL2','w').write(f\"{d['final']} {d['status']}\n\")"
  touch $D/report2.done; log "report2: $(cat $D/FINAL2)"
  read F S < $D/FINAL2
fi
if [ ! -f $D/videos.done ]; then
  T=$(echo $F | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
  OUT=media/elements_${T}_$(date +%Y%m%d)
  nice $PY -u scripts/elem_media.py --ckpt $F --base $BASE --out $OUT --report $D/report.md >> $D/videos.log 2>&1 && {
    mkdir -p $MAIN/$OUT; cp -n $OUT/* $MAIN/$OUT/ 2>/dev/null; touch $D/videos.done; log "videos of $F in $OUT"; }
fi
touch $D/ALL_DONE; log "done"
