#!/bin/bash
# el3a driver (25 Dec 2026), Studio, worktree elements2: copies el3a's checkpoints back from the M1 Max every 5 min, evaluates them
# here with the same sets, seeds and evals file as el2a (base el1a 1200 measured by driver2 on this code), from 750 also old_hard + gen2
# and the hard sets; failure breakdown (sliding gates / movers) of el1a 1200 and el3a's pick; report over el2a + el3a against
# el1a 1200 -> runs/el/report_el3.md, FINAL_el3; clips of the pick.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals3 runs/el3a
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver3.log; }
sync3() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $R:$RD/runs/el3a/ runs/el3a/ 2>/dev/null; }
running() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name el3a|el3a/launch.sh" >/dev/null' 2>/dev/null; }
ev() {
  local c=$1 tag=$2
  [ -f $D/evals3/$tag.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals3.log 2>&1
  if [ "$3" = full ]; then
    local t=$(echo $c | sed 's|runs/||; s|/|_|g; s|\.pt$||')
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_$t.json >> $D/evals3.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals3.log 2>&1
  fi
  touch $D/evals3/$tag.done; log "done $c"
}
log "driver3 started (PID $$)"
while true; do
  running && sync3
  pend=0
  for it in 300 600 800 1000; do
    c=runs/el3a/ckpt_$(printf %05d $it).pt
    if [ -f $c ]; then sleep 5; if [ $it -ge 800 ]; then ev $c el3a_$it full; else ev $c el3a_$it; fi; else pend=1; fi
  done
  [ $pend = 0 ] && break
  if ! running; then sync3; [ -f runs/el3a/ckpt_01000.pt ] || { sleep 600; running || { log "el3a not running and incomplete"; [ -f runs/el3a/ckpt_00800.pt ] || exit 1; break; }; }; fi
  sleep 300
done
while [ ! -f $D/evals2/base_el1a.done ]; do sleep 120; done
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el1a/ckpt_01200.pt --runs el2a el3a --json $D/report_el3.json --md $D/report_el3.md >> $D/driver3.log 2>&1
$PY -c "import json; d=json.load(open('$D/report_el3.json')); open('$D/FINAL_el3','w').write(f\"{d['final']} {d['status']}\n\")"
log "report: $(cat $D/FINAL_el3)"
read F S < $D/FINAL_el3
P3=$(ls runs/el3a/ckpt_01000.pt runs/el3a/ckpt_00800.pt 2>/dev/null | head -1)
case $F in runs/el3a/*) P3=$F;; esac
nice $PY -u scripts/elem_failures.py runs/el1a/ckpt_01200.pt $P3 --sets mgate movers --seed 11 --out results/elements/failures_v2.jsonl >> $D/driver3.log 2>&1
log "failure breakdown el1a 1200 vs $P3 in results/elements/failures_v2.jsonl"
T=$(echo $P3 | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
OUT=media/elements_${T}_$(date +%Y%m%d)
nice $PY -u scripts/elem_media.py --ckpt $P3 --base runs/el1a/ckpt_01200.pt --out $OUT --sets mgate movers hgate2 ldl --report $D/report_el3.md >> $D/videos3.log 2>&1 && {
  mkdir -p $MAIN/$OUT; cp -n $OUT/* $MAIN/$OUT/ 2>/dev/null; log "videos of $P3 in $OUT"; }
touch $D/ALL_DONE_el3; log "done"
