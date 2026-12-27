#!/bin/bash
# driver4b (25 Dec 2026 03:46): driver4 restarted with the clips and the daily reel moved to the M1 Pro (runs/el/m1pro_media.sh);
# evaluations stay on the Studio. Its first act: wait for driver4's last evaluation (hgt1 100, PID 60333) and mark it done.
# Consolidation + horizontal-gate test driver (25 Dec 2026), Studio, worktree elements2.
#  - el2c (Studio) and el3c (M1 Max, copied back every 5 min): evaluated here at 200/400/600 on the element sets (seeds 11/12), plus
#    old_hard + gen2 and the hard sets (same evals file and base, el1a 1200, as report_el2/el3);
#  - hgt0 (control) / hgt1 (horizontal-gate shaping), 300 iterations from el2a 1000: hgate2 + everything2 at 100/200/300, old_hard +
#    gen2 at 300; hgate diagnosis (hgate_diag.py) of both at 300;
#  - report over el2c + el3c -> report_el4.md / FINAL_el4; failure breakdown (sliding gates / movers) of both picks; clips of the
#    passing pick(s) into media/elements_<run>_<iter>_<date>/, cp -n to the main repo.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals4 runs/el3c
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver4.log; }
sync3() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='best.pt' --include='metrics.jsonl' --include='train.log' --include='cmd.sh' --exclude='*' $R:$RD/runs/el3c/ runs/el3c/ 2>/dev/null; }
rrun() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name el3c" >/dev/null' 2>/dev/null; }
lrun() { pgrep -f "train.py --name $1 " >/dev/null; }
gen() { local t=$(echo $1 | sed 's|runs/||; s|/|_|g; s|\.pt$||'); nice $PY -u scripts/gen_suite.py $1 --only old_hard,gen2 --out results/gen/el_studio_$t.json >> $D/evals4.log 2>&1; }
ev() {   # ckpt tag full|hg|hgfull
  local c=$1 tag=$2
  [ -f $D/evals4/$tag.done ] && return 0
  log "evaluating $c ($3)"
  case $3 in
    full) nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals4.log 2>&1; gen $c
          nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals4.log 2>&1;;
    hg) nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 --seeds 11 12 --out $EV >> $D/evals4.log 2>&1;;
    hgfull) nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 ldl --seeds 11 12 --out $EV >> $D/evals4.log 2>&1; gen $c
            nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag4.log 2>&1;;
  esac
  touch $D/evals4/$tag.done; log "done $c"
}
log "driver4b started (PID $$)"
while kill -0 60333 2>/dev/null; do sleep 30; done; touch $D/evals4/hgt1_100.done; log "done runs/hgt1/ckpt_00100.pt (driver4)"
while true; do
  rrun && sync3
  pend=0
  for it in 100 200 300; do for n in hgt0 hgt1; do
    c=runs/$n/ckpt_$(printf %05d $it).pt
    if [ -f $c ]; then sleep 5; if [ $it = 300 ]; then ev $c ${n}_$it hgfull; else ev $c ${n}_$it hg; fi
    elif lrun $n; then pend=1; fi
  done; done
  for it in 200 400 600; do for n in el2c el3c; do
    c=runs/$n/ckpt_$(printf %05d $it).pt
    if [ -f $c ]; then sleep 5; ev $c ${n}_$it full
    elif { [ $n = el2c ] && lrun el2c; } || { [ $n = el3c ] && rrun; }; then pend=1; fi
  done; done
  [ $pend = 0 ] && break
  sleep 120
done
rrun || sync3
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el1a/ckpt_01200.pt --runs el2c el3c --json $D/report_el4.json --md $D/report_el4.md >> $D/driver4.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el2a/ckpt_01000.pt --runs hgt0 hgt1 --json $D/report_hgt.json --md $D/report_hgt.md >> $D/driver4.log 2>&1
$PY -c "import json; d=json.load(open('$D/report_el4.json')); open('$D/FINAL_el4','w').write(f\"{d['final']} {d['status']}\n\")"
log "report: $(cat $D/FINAL_el4)"
best() { ls runs/$1/ckpt_00600.pt runs/$1/ckpt_00400.pt 2>/dev/null | head -1; }
$PY - "$D/report_el4.json" > $D/picks4 <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows", {})
for run in ("el2c", "el3c"):
    rs = [c for c, r in rows.items() if f"runs/{run}/" in c and r.get("old_hard") is not None]
    ok = [c for c in rs if rows[c].get("passes")]
    pick = max(ok or rs, key=lambda c: rows[c].get("everything.success") or 0, default=None)
    print(run, pick or "-", "pass" if ok else "fail")
PY
log "picks: $(tr '\n' ';' < $D/picks4)"
P2=$(awk '$1=="el2c"{print $2}' $D/picks4); P3=$(awk '$1=="el3c"{print $2}' $D/picks4)
[ -f "$P2" ] || P2=$(best el2c); [ -f "$P3" ] || P3=$(best el3c)
nice $PY -u scripts/elem_failures.py $P2 $P3 --sets mgate movers --seed 11 --out results/elements/failures_v4.jsonl >> $D/driver4.log 2>&1
log "failure breakdown $P2 vs $P3 in results/elements/failures_v4.jsonl"
for P in $(awk '$3=="pass"{print $2}' $D/picks4); do
  T=$(echo $P | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
  OUT=media/elements_${T}_$(date +%Y%m%d)
  [ -e $OUT ] && { log "$OUT exists, skipped"; continue; }
  bash $D/m1pro_media.sh $P $OUT runs/el1a/ckpt_01200.pt $D/report_el4.md "" ldl mgate movers hgate2 everything2 && log "videos of $P in $OUT (M1 Pro)"
done
while pgrep -f "media_fix2.sh|hgate_clips.py" >/dev/null; do sleep 60; done
bash $D/reel2.sh >> $D/driver4.log 2>&1
touch $D/ALL_DONE_el4; log "done"
