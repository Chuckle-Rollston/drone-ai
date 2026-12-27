#!/bin/bash
# driver25 (26 Dec 2026), Studio + M1 Max: hgm3 (continuation of hgm2 400, 600 iterations). Evaluates 200/400/600 on the movers sets
# plus the standard ones (full sets at 600), chatter at 400/600; report_movers3.md + movers_rates3.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals25
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver25.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals25/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals25.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals25.log 2>&1
  touch $D/evals25/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
run_remote() { local n=$1 L=$2
  ssh $X "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $X:$RD/runs/$n/
  ssh $X "cd ~/$RD && bash runs/$n/cmd.sh > runs/$n/train.log 2>&1" &
  local sp=$!; log "$n started on the M1 Max"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it "$S"; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver25 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/
run_remote hgm3 600 "200 400" || { log "hgm3 failed"; exit 1; }
ev hgm3 200 "$S"; ev hgm3 400 "$S"; ev hgm3 600 "$S hard mloop hairpin"
nice $PY -u scripts/action_smoothness.py runs/hgm3/ckpt_00400.pt runs/hgm3/ckpt_00600.pt --out results/elements/smoothness.jsonl >> $D/chatter25.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm2 hgm3 --json $D/report_movers3.json --md $D/report_movers3.md >> $D/driver25.log 2>&1
$PY - > $D/movers_rates3.md <<'PY'
import json, collections
r = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] in ("movers", "movers_hard", "mgate", "mgate_hard") and any(f"runs/{x}/" in d["checkpoint"] for x in ("hgs1", "hgm2", "hgm3")):
        r[d["checkpoint"]][d["set"]].append(d["success_rate"])
print("| checkpoint | movers | movers_hard | mgate | mgate_hard |\n|---|---|---|---|---|")
for k in sorted(r):
    f = lambda s: f"{100 * sum(r[k][s]) / len(r[k][s]):.1f}" if r[k][s] else "-"
    print(f"| `{k}` | {f('movers')} | {f('movers_hard')} | {f('mgate')} | {f('mgate_hard')} |")
PY
touch $D/ALL_DONE_25; log "done"
