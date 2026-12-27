#!/bin/bash
# driver6 (25 Dec 2026 05:00): driver4/4b copied el3c back only while it was running, so el3c 400/600 were never evaluated (el3c had
# finished; only 200 was in report_el4). Evaluates them now (Studio, full, same sets/seeds/evals file), rewrites report_el4.md,
# re-runs the failure breakdown for el2c 600 vs el3c's pick, renders el3c's pick on the M1 Pro if it passes, waits for the el2c 600
# render (m1pro_media PID 69992, started by driver4b), then joins the daily reel (reel2.sh, M1 Pro).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl
SETS="ldl hgate2 movers mgate everything2"
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver4.log; }
log "driver6 started (PID $$)"
for it in 400 600; do
  c=runs/el3c/ckpt_00$it.pt; [ -f $D/evals4/el3c_$it.done ] && continue
  log "evaluating $c (full)"
  nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals4.log 2>&1
  nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_el3c_ckpt_00$it.json >> $D/evals4.log 2>&1
  nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals4.log 2>&1
  touch $D/evals4/el3c_$it.done; log "done $c"
done
$PY scripts/elem_report.py --v2 --evals $EV --base runs/el1a/ckpt_01200.pt --runs el2c el3c --json $D/report_el4.json --md $D/report_el4.md >> $D/driver4.log 2>&1
$PY -c "import json; d=json.load(open('$D/report_el4.json')); open('$D/FINAL_el4','w').write(f\"{d['final']} {d['status']}\n\")"
$PY - "$D/report_el4.json" > $D/picks4 <<'PY'
import json, sys
rows = json.load(open(sys.argv[1])).get("rows", {})
for run in ("el2c", "el3c"):
    rs = [c for c, r in rows.items() if f"runs/{run}/" in c and r.get("old_hard") is not None]
    ok = [c for c in rs if rows[c].get("passes")]
    pick = max(ok or rs, key=lambda c: rows[c].get("everything.success") or 0, default=None)
    print(run, pick or "-", "pass" if ok else "fail")
PY
log "report (with el3c 400/600): $(cat $D/FINAL_el4); picks: $(tr '\n' ';' < $D/picks4)"
P3=$(awk '$1=="el3c"{print $2}' $D/picks4)
nice $PY -u scripts/elem_failures.py runs/el2c/ckpt_00600.pt $P3 --sets mgate movers --seed 11 --out results/elements/failures_v4.jsonl >> $D/driver4.log 2>&1
log "failure breakdown el2c 600 vs $P3 appended to results/elements/failures_v4.jsonl"
if awk '$1=="el3c" && $3=="pass"' $D/picks4 | grep -q .; then
  T=$(echo $P3 | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||'); OUT=media/elements_${T}_$(date +%Y%m%d)
  [ -e $OUT ] || { bash $D/m1pro_media.sh $P3 $OUT runs/el1a/ckpt_01200.pt $D/report_el4.md "" ldl mgate movers hgate2 everything2 && log "videos of $P3 in $OUT (M1 Pro)"; }
fi
while kill -0 69992 2>/dev/null || pgrep -f "media_fix3.sh|media_fix2.sh" >/dev/null; do sleep 60; done
bash $D/reel2.sh >> $D/driver4.log 2>&1
touch $D/ALL_DONE_el4; log "done"
