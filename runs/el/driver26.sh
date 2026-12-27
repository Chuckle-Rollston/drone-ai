#!/bin/bash
# driver26 (26 Dec 2026), Studio + M1 Pro + M1 Max: sliding-gate oracle imitation. Waits for the oracle demos (runs/mgate_demos/o05,
# recorded on the M1 Pro), then for driver25 (hgm3 evaluations); picks the base among hgm3 600 / 400 and hgm2 400 (runs/el/
# pick_hgm4_base.py: base rule + chatter, then mgate_hard + movers_hard); runs hgm4 (400) and hgm4c (300) on the M1 Max; evaluates
# hgm4 200/400 and hgm4c 200/300 (full sets at hgm4 400 and hgm4c 300), chatter; report_mgate4.md + mgate_rates4.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals26 runs/mgate_demos
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver26.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals26/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals26.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals26.log 2>&1
  touch $D/evals26/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
run_remote() { local n=$1 L=$2
  ssh $X "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $X:$RD/runs/$n/
  ssh $X "cd ~/$RD && BASE=$BASE bash runs/$n/cmd.sh > runs/$n/train.log 2>&1" &
  local sp=$!; log "$n started on the M1 Max"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it "$S"; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver26 started (PID $$)"
until ssh $P "test -f ~/$RD/runs/mgate_demos/o05/summary.json"; do
  if ! ssh $P "pgrep -f record_mgate_demos >/dev/null"; then
    sleep 20; ssh $P "test -f ~/$RD/runs/mgate_demos/o05/summary.json" || { log "oracle recording failed"; exit 1; }
  fi
  sleep 120
done
rsync -aq $P:$RD/runs/mgate_demos/o05 runs/mgate_demos/ && rsync -aq $P:$RD/runs/mgate_demos/o05.log runs/mgate_demos/
log "oracle demos: $(cat runs/mgate_demos/o05/summary.json)"
until [ -f $D/ALL_DONE_25 ]; do grep -q failed $D/driver25.log && break; sleep 120; done
BASE=$($PY runs/el/pick_hgm4_base.py 2>> $D/driver26.log); log "hgm4 base: $BASE"
[ -n "$BASE" ] || { log "no base: failed"; exit 1; }
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/
ssh $X "mkdir -p ~/$RD/runs/mgate_demos ~/$RD/$(dirname $BASE)"; rsync -aq runs/mgate_demos/o05 $X:$RD/runs/mgate_demos/
ssh $X "test -f ~/$RD/$BASE" || rsync -aq $BASE $X:$RD/$BASE
run_remote hgm4 400 "200" || { log "hgm4 failed"; exit 1; }
ev hgm4 200 "$S"; ev hgm4 400 "$S hard mloop hairpin"
run_remote hgm4c 300 "100 200" || { log "hgm4c failed"; exit 1; }
ev hgm4c 100 "$S"; ev hgm4c 200 "$S hard mloop hairpin"; ev hgm4c 300 "$S hard mloop hairpin"
nice $PY -u scripts/action_smoothness.py runs/hgm4/ckpt_00400.pt runs/hgm4c/ckpt_00200.pt runs/hgm4c/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter26.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm2 hgm3 hgm4 hgm4c --json $D/report_mgate4.json --md $D/report_mgate4.md >> $D/driver26.log 2>&1
$PY - > $D/mgate_rates4.md <<'PY'
import json, collections
r = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] in ("movers", "movers_hard", "mgate", "mgate_hard") and any(f"runs/{x}/" in d["checkpoint"] for x in ("hgm2", "hgm3", "hgm4", "hgm4c")):
        r[d["checkpoint"]][d["set"]].append(d["success_rate"])
print("| checkpoint | movers | movers_hard | mgate | mgate_hard |\n|---|---|---|---|---|")
for k in sorted(r):
    f = lambda s: f"{100 * sum(r[k][s]) / len(r[k][s]):.1f}" if r[k][s] else "-"
    print(f"| `{k}` | {f('movers')} | {f('movers_hard')} | {f('mgate')} | {f('mgate_hard')} |")
PY
touch $D/ALL_DONE_26; log "done"
