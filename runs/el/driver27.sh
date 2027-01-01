#!/bin/bash
# driver27 (26 Dec 2026), Studio + M1 Pro: hgm4b (400) then hgm4bc (300) on the M1 Pro under the M1 Pro lock, once the oracle
# recording there has finished; base hgm3 600 (26 Dec 04:10; was hgm2 400 when first written). Evaluates hgm4b 200/400 and hgm4bc 200/300 on the Studio (full sets at the last two),
# chatter; report_mgate4b.md (with hgm4 / hgm4c when present) + mgate_rates4b.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; BASE=runs/hgm3/ckpt_00600.pt
PE="ENVS=2048 RSS=13 BANK=4096 CHUNK=256 BASE=$BASE"
mkdir -p $D/evals27
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver27.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals27/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals27.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals27.log 2>&1
  touch $D/evals27/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard hgate2 everything2 ldl"
run_remote() { local n=$1 L=$2
  ssh $P "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $P:$RD/runs/$n/
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$n elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; $PE bash runs/$n/cmd.sh > runs/$n/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
  local sp=$!; log "$n queued on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it "$S"; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver27 started (PID $$)"
until ssh $P "test -f ~/$RD/runs/mgate_demos/o05/summary.json"; do sleep 120; done
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgm3"; ssh $P "test -f ~/$RD/$BASE" || rsync -aq $BASE $P:$RD/$BASE
run_remote hgm4b 400 "200" || { log "hgm4b failed"; exit 1; }
ev hgm4b 200 "$S"; ev hgm4b 400 "$S hard mloop hairpin"
run_remote hgm4bc 300 "100 200" || { log "hgm4bc failed"; exit 1; }
ev hgm4bc 200 "$S hard mloop hairpin"; ev hgm4bc 300 "$S hard mloop hairpin"
nice $PY -u scripts/action_smoothness.py runs/hgm4b/ckpt_00400.pt runs/hgm4bc/ckpt_00200.pt runs/hgm4bc/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter27.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm2 hgm4 hgm4c hgm4b hgm4bc --json $D/report_mgate4b.json --md $D/report_mgate4b.md >> $D/driver27.log 2>&1
$PY - > $D/mgate_rates4b.md <<'PY'
import json, collections
r = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] in ("movers", "movers_hard", "mgate", "mgate_hard") and any(f"runs/{x}/" in d["checkpoint"] for x in ("hgm2", "hgm4", "hgm4c", "hgm4b", "hgm4bc")):
        r[d["checkpoint"]][d["set"]].append(d["success_rate"])
print("| checkpoint | movers | movers_hard | mgate | mgate_hard |\n|---|---|---|---|---|")
for k in sorted(r):
    f = lambda s: f"{100 * sum(r[k][s]) / len(r[k][s]):.1f}" if r[k][s] else "-"
    print(f"| `{k}` | {f('movers')} | {f('movers_hard')} | {f('mgate')} | {f('mgate_hard')} |")
PY
touch $D/ALL_DONE_27; log "done"
