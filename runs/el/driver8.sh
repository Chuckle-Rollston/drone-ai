#!/bin/bash
# driver8 (25 Dec 2026), Studio. Base el2c 600.
#  hgt4 (Studio): hgate2 + everything2 at 200; full at 400 (+ hgate_diag, hgate_warm_eval). If its hgate2 climb pass (two-seed mean) is
#  >= 0.20 (el2c 0.106, hgt1-3 0.10-0.16), launches hgt4c and evaluates it in full at 200 / 400 / 500; else logs and stops that line.
#  el3e (M1 Max): copied back every pass, full at 200 / 400. Reports report_hgt4.md, report_el3e.md (vs el2c 600); el3e base rule;
#  clips of passing picks on the M1 Pro.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
R=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
SETS="ldl hgate2 movers mgate everything2"
mkdir -p $D/evals8 runs/el3e
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver8.log; }
sync3() { rsync -aq --include='ckpt_*.pt' --include='last.pt' --include='metrics.jsonl' --include='train.log' --include='cmd.sh' --exclude='*' $R:$RD/runs/el3e/ runs/el3e/ 2>/dev/null; }
rrun() { ssh -o ConnectTimeout=10 $R 'pgrep -f "train.py --name el3e" >/dev/null' 2>/dev/null; }
lrun() { pgrep -f "train.py --name $1 " >/dev/null; }
tg() { echo $1 | sed 's|runs/||; s|/|_|g; s|\.pt$||'; }
ev() {
  local c=$1 tag=$(tg $1)
  [ -f $D/evals8/$tag.done ] && return 0
  log "evaluating $c ($2)"
  if [ $2 = hg ]; then
    nice $PY -u scripts/elem_eval.py $c --sets hgate2 everything2 --seeds 11 12 --out $EV >> $D/evals8.log 2>&1
  else
    nice $PY -u scripts/elem_eval.py $c --sets $SETS --seeds 11 12 --out $EV >> $D/evals8.log 2>&1
    nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_$tag.json >> $D/evals8.log 2>&1
    nice $PY -u scripts/elem_eval.py $c --sets hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals8.log 2>&1
    if [ $2 = fulldiag ]; then nice $PY -u scripts/hgate_diag.py $c >> $D/hgate_diag8.log 2>&1; nice $PY -u scripts/hgate_warm_eval.py $c >> $D/hgate_diag8.log 2>&1; fi
  fi
  touch $D/evals8/$tag.done; log "done $c"
}
climb() { $PY - $1 $EV <<'PY'
import json, sys
c, ev = sys.argv[1:]
v = [json.loads(l)["hgate"]["climb"]["rate"] for l in open(ev) if '"hgate2"' in l and json.loads(l)["checkpoint"] == c and json.loads(l)["set"] == "hgate2"]
print(f"{sum(v) / len(v):.3f}" if v else "0")
PY
}
log "driver8 started (PID $$)"
dec=""
while true; do
  sync3; pend=0
  [ -f runs/hgt4/ckpt_00200.pt ] && ev runs/hgt4/ckpt_00200.pt hg || pend=1
  if [ -f runs/hgt4/ckpt_00400.pt ]; then
    while lrun hgt4; do sleep 30; done
    ev runs/hgt4/ckpt_00400.pt fulldiag
    if [ -z "$dec" ]; then
      cr=$(climb runs/hgt4/ckpt_00400.pt)
      if $PY -c "import sys; sys.exit(0 if float('$cr') >= 0.20 else 1)"; then
        dec=go; [ -f runs/hgt4c/train.log ] || { (nohup bash runs/hgt4c/cmd.sh > runs/hgt4c/train.log 2>&1 &); log "hgt4 400 climb pass $cr >= 0.20: hgt4c launched"; }
      else dec=stop; log "hgt4 400 climb pass $cr < 0.20: no consolidation"; fi
    fi
  else pend=1; fi
  if [ "$dec" = go ]; then
    for it in 200 400 500; do c=runs/hgt4c/ckpt_00$it.pt
      if [ -f $c ]; then sleep 5; [ $it = 500 ] && ev $c fulldiag || ev $c full; else pend=1; fi; done
    [ ! -f runs/hgt4c/ckpt_00500.pt ] && ! lrun hgt4c && sleep 90 && ! lrun hgt4c && [ ! -f runs/hgt4c/ckpt_00500.pt ] && { log "hgt4c stopped early"; dec=stop; }
  fi
  for it in 200 400; do c=runs/el3e/ckpt_00$it.pt
    if [ -f $c ]; then ev $c full; elif rrun; then pend=1; fi; done
  [ ! -f runs/hgt4/ckpt_00400.pt ] && ! lrun hgt4 && { log "hgt4 stopped early"; break; }
  [ $pend = 0 ] && break
  sleep 120
done
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgt4 hgt4c --json $D/report_hgt4.json --md $D/report_hgt4.md >> $D/driver8.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs el3e el3d --json $D/report_el3e.json --md $D/report_el3e.md >> $D/driver8.log 2>&1
$PY - $D $B <<'PY' > $D/picks8
import json, sys
D, B = sys.argv[1:]
for name, run in (("hgt4", ("hgt4", "hgt4c")), ("el3e", ("el3e",))):
    rows = json.load(open(f"{D}/report_{name}.json"))["rows"]; b = rows.get(B, {})
    rs = [c for c, r in rows.items() if any(f"runs/{x}/" in c for x in run) and r.get("old_hard") is not None]
    ok = [c for c in rs if rows[c].get("passes")]
    key = (lambda c: rows[c].get("hgate.hgate.climb") or 0) if name == "hgt4" else (lambda c: rows[c].get("everything.success") or 0)
    pick = max(ok or rs, key=key, default=None); extra = ""
    if name == "el3e" and pick:
        r = rows[pick]; g = lambda k: (r.get(k) or 0) - (b.get(k) or 0)
        extra = " BASE" if ok and g("hard.success") >= 0 and g("ldl.success") >= 0 and g("mgate.success") > 0 and g("movers.success") > 0 else " notbase"
    print(name, pick or "-", ("pass" if ok else "fail") + extra)
PY
log "picks: $(tr '\n' ';' < $D/picks8)"
grep -q BASE $D/picks8 && touch $D/BASE_el3e
for P in $(awk '$3=="pass"{print $2}' $D/picks8); do
  T=$(echo $P | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||'); OUT=media/elements_${T}_$(date +%Y%m%d)
  [ -e $OUT ] || { bash $D/m1pro_media.sh $P $OUT $B $D/report_$( [[ $P == *el3e* ]] && echo el3e || echo hgt4 ).md "" hgate2 ldl mgate movers everything2 && log "videos of $P in $OUT (M1 Pro)"; }
done
touch $D/ALL_DONE_8; log "done"
