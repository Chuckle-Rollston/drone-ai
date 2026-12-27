#!/bin/bash
# driver21 (25 Dec 2026), Studio + M1 Max: moving-element push. Baselines hgs1 400 / hgs2 400 on movers_hard + mgate_hard; hgm1 then
# hgm1c on the M1 Max; evaluates hgm1 200/400, hgm1c 200/300/400 on movers, movers_hard, mgate, mgate_hard, hgate2, everything2, ldl
# + old_hard/gen2 (full element sets at hgm1c 400); chatter for hgm1 400 and hgm1c 400; report_movers.md + movers_rates.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals21
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver21.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $X:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals21/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals21.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals21.log 2>&1
  touch $D/evals21/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
run_remote() { local n=$1 L=$2
  ssh $X "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $X:$RD/runs/$n/
  ssh $X "cd ~/$RD && bash runs/$n/cmd.sh > runs/$n/train.log 2>&1" &
  local sp=$!; log "$n started on the M1 Max"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it "$S"; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver21 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/
run_remote hgm1 400 "200" &
RP=$!
for c in hgs1 hgs2; do [ -f $D/evals21/${c}_base.done ] || { log "baseline $c"; nice $PY -u scripts/elem_eval.py runs/$c/ckpt_00400.pt --sets movers_hard mgate_hard --seeds 11 12 --out $EV >> $D/evals21.log 2>&1; touch $D/evals21/${c}_base.done; }; done
wait $RP || { log "hgm1 failed"; exit 1; }
ev hgm1 200 "$S"; ev hgm1 400 "$S"
run_remote hgm1c 400 "200 300" || { log "hgm1c failed"; exit 1; }
ev hgm1c 200 "$S"; ev hgm1c 300 "$S"; ev hgm1c 400 "$S hard mloop hairpin"
nice $PY -u scripts/action_smoothness.py runs/hgm1/ckpt_00400.pt runs/hgm1c/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter21.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgs1 hgs2 hgm1 hgm1c --json $D/report_movers.json --md $D/report_movers.md >> $D/driver21.log 2>&1
$PY - > $D/movers_rates.md <<'PY'
import json, collections
r = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] in ("movers", "movers_hard", "mgate", "mgate_hard") and any(f"runs/{x}/" in d["checkpoint"] for x in ("el2c", "hgs1", "hgs2", "hgm1", "hgm1c")):
        r[d["checkpoint"]][d["set"]].append(d["success_rate"])
print("| checkpoint | movers | movers_hard | mgate | mgate_hard |\n|---|---|---|---|---|")
for k in sorted(r):
    f = lambda s: f"{100 * sum(r[k][s]) / len(r[k][s]):.1f}" if r[k][s] else "-"
    print(f"| `{k}` | {f('movers')} | {f('movers_hard')} | {f('mgate')} | {f('mgate_hard')} |")
PY
touch $D/ALL_DONE_21; log "done"
