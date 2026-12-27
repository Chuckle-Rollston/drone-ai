#!/bin/bash
# el2 driver (25 Dec 2026), worktree elements2 (branch elements-perf2 = elements + perf e179585). All evaluations on the Studio with
# this worktree's code: the el2 base el1a 1200 and the chain base hd1a 1200 re-measured here, then el2a at 250/500/750/1000 on
# ldl hgate2 movers mgate everything2 (seeds 11/12); from 750 also old_hard + gen2 and the hard sets. Report against el1a 1200
# (pass rule: old_hard and gen2 within 2 points) -> runs/el/report_el2.md, FINAL_el2; then clips of the pick (elem_media.py).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals2
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver2.log; }
ev() {  # ckpt tag full
  local c=$1 tag=$2
  [ -f $D/evals2/$tag.done ] && return 0
  [ -f $c ] || return 1
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals2.log 2>&1
  if [ "$3" = full ]; then
    local t=$(echo $c | sed 's|runs/||; s|/|_|g; s|\.pt$||')
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_$t.json >> $D/evals2.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals2.log 2>&1
  fi
  touch $D/evals2/$tag.done; log "done $c"
}
log "driver2 started (PID $$)"
ev runs/el1a/ckpt_01200.pt base_el1a full
ev runs/el_base/hd1a_ckpt_01200.pt base_hd1a full
for it in 300 600 800 1000; do
  c=runs/el2a/ckpt_$(printf %05d $it).pt
  while [ ! -f $c ]; do pgrep -f 'train.py --name el2a ' >/dev/null || [ -f $c ] || { log "el2a stopped before $c"; break 2; }; sleep 120; done
  sleep 30; [ $it -ge 800 ] && ev $c el2a_$it full || ev $c el2a_$it
done
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el1a/ckpt_01200.pt --runs el2a el_base --json $D/report_el2.json --md $D/report_el2.md >> $D/driver2.log 2>&1
$PY -c "import json; d=json.load(open('$D/report_el2.json')); open('$D/FINAL_el2','w').write(f\"{d['final']} {d['status']}\n\")"
log "report: $(cat $D/FINAL_el2)"
read F S < $D/FINAL_el2
T=$(echo $F | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
OUT=media/elements_${T}_$(date +%Y%m%d)
nice $PY -u scripts/elem_media.py --ckpt $F --base runs/el1a/ckpt_01200.pt --out $OUT --sets ldl hgate2 mgate movers everything2 --report $D/report_el2.md >> $D/videos2.log 2>&1 && {
  mkdir -p $MAIN/$OUT; cp -n $OUT/* $MAIN/$OUT/ 2>/dev/null; log "videos of $F in $OUT"; }
touch $D/ALL_DONE_el2; log "done"
