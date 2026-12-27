#!/bin/bash
# driver7 (25 Dec 2026), Studio, worktree elements2. Base: el2c 600 (Studio evaluations already in the evals file).
#  hgt3 (Studio): hgate2 + everything2 at 300, full at 500 (elements, old_hard + gen2, hard sets, hgate_diag); then launches hgt3c from
#  hgt3 500 and evaluates it in full at 200 / 400 / 500 (+ hgate_diag at 500) -> report_hgt3.md (hgt3 + hgt3c vs el2c 600).
#  el3d (M1 Max): copied back every pass (whether or not it is still running), full at 200 / 400 / 600 -> report_el3d.md (vs el2c 600);
#  failure breakdown el2c 600 vs el3d pick; the base rule (passes, >= el2c on hard and ldl, better on mgate and movers) -> BASE_el3d.
#  Clips of the passing picks render on the M1 Pro (m1pro_media.sh).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals7 runs/el3d
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver7.log; }
sync3() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --include='cmd.sh' --exclude='*' $R:$RD/runs/el3d/ runs/el3d/ 2>/dev/null; }
rrun() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name el3d" >/dev/null' 2>/dev/null; }
lrun() { pgrep -f "train.py --name $1 " >/dev/null; }
tg() { echo $1 | sed 's|runs/||; s|/|_|g; s|\.pt$||'; }
ev() {   # ckpt mode(full|hg|fulldiag)
  local c=$1 tag=$(tg $1)
  [ -f $D/evals7/$tag.done ] && return 0
  log "evaluating $c ($2)"
  if [ $2 = hg ]; then
    nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 --seeds 11 12 --out $EV >> $D/evals7.log 2>&1
  else
    nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals7.log 2>&1
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_$tag.json >> $D/evals7.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals7.log 2>&1
    [ $2 = fulldiag ] && nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag7.log 2>&1
  fi
  touch $D/evals7/$tag.done; log "done $c"
}
log "driver7 started (PID $$)"
started_c=0
while true; do
  sync3; pend=0
  for it in 300 500; do c=runs/hgt3/ckpt_00$it.pt
    if [ -f $c ]; then sleep 5; [ $it = 500 ] && ev $c fulldiag || ev $c hg; else pend=1; fi; done
  if [ -f runs/hgt3/ckpt_00500.pt ] && [ $started_c = 0 ] && [ ! -f runs/hgt3c/train.log ]; then
    while lrun hgt3; do sleep 30; done
    (nohup bash runs/hgt3c/cmd.sh > runs/hgt3c/train.log 2>&1 &); started_c=1; log "hgt3c launched"
  fi
  for it in 200 400 500; do c=runs/hgt3c/ckpt_00$it.pt
    if [ -f $c ]; then sleep 5; [ $it = 500 ] && ev $c fulldiag || ev $c full; else pend=1; fi; done
  for it in 200 400 600; do c=runs/el3d/ckpt_00$it.pt
    if [ -f $c ]; then ev $c full; elif rrun; then pend=1; fi; done
  [ $pend = 0 ] && break
  if [ ! -f runs/hgt3/ckpt_00500.pt ] && ! lrun hgt3; then log "hgt3 stopped early"; break; fi
  if [ -f runs/hgt3c/train.log ] && [ ! -f runs/hgt3c/ckpt_00500.pt ] && ! lrun hgt3c; then log "hgt3c stopped early"; break; fi
  sleep 120
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt3 hgt3c --json $D/report_hgt3.json --md $D/report_hgt3.md >> $D/driver7.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs el3d --json $D/report_el3d.json --md $D/report_el3d.md >> $D/driver7.log 2>&1
$PY - $D $B <<'PY' > $D/picks7
import json, sys
D, B = sys.argv[1:]
for name, run in (("hgt3", ("hgt3", "hgt3c")), ("el3d", ("el3d",))):
    d = json.load(open(f"{D}/report_{name}.json")); rows = d["rows"]; b = rows.get(B, {})
    rs = [c for c, r in rows.items() if any(f"runs/{x}/" in c for x in run) and r.get("old_hard") is not None]
    ok = [c for c in rs if rows[c].get("passes")]
    pick = max(ok or rs, key=lambda c: (rows[c].get("hgate.hgate.climb") or 0) if name == "hgt3" else (rows[c].get("everything.success") or 0), default=None)
    extra = ""
    if name == "el3d" and pick:
        r = rows[pick]; g = lambda k, o: (r.get(k) or 0) - (b.get(k) or 0)
        base = bool(ok) and g("hard.success", 0) >= 0 and g("ldl.success", 0) >= 0 and g("mgate.success", 0) > 0 and g("movers.success", 0) > 0
        extra = " BASE" if base else " notbase"
    print(name, pick or "-", ("pass" if ok else "fail") + extra)
PY
log "picks: $(tr '\n' ';' < $D/picks7)"
grep -q BASE $D/picks7 && touch $D/BASE_el3d
P=$(awk '$1=="el3d"{print $2}' $D/picks7)
[ -f "$P" ] && nice $PY -u scripts/elem_failures.py $B $P --sets mgate movers --seed 11 --out results/elements/failures_v7.jsonl >> $D/driver7.log 2>&1
for P in $(awk '$3=="pass"{print $2}' $D/picks7); do
  T=$(echo $P | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||'); OUT=media/elements_${T}_$(date +%Y%m%d)
  [ -e $OUT ] || { bash $D/m1pro_media.sh $P $OUT $B $D/report_$( [[ $P == *el3d* ]] && echo el3d || echo hgt3 ).md "" hgate2 ldl mgate movers everything2 && log "videos of $P in $OUT (M1 Pro)"; }
done
touch $D/ALL_DONE_7; log "done"
