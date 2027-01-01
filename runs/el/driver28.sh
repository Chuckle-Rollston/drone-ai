#!/bin/bash
# driver28 (26 Dec 2026), Studio + M1 Pro: online dive expert. hgd4 (500) then hgd4c (400) on the M1 Pro under the M1 Pro lock (after
# the oracle recording there). Evaluates hgd4 300/500 and hgd4c 200/400 on the Studio (hgdive hgate2 everything2 ldl; full sets at
# hgd4c 400 and hgd4 500), chatter; report_dive4.md + dive_rates4.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals28
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver28.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 full=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals28/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgdive hgate2 everything2 ldl $( [ "$full" = 1 ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals28.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals28.log 2>&1
  touch $D/evals28/${n}_$it.done; log "done $c"; }
run_remote() { local n=$1 L=$2
  ssh $P "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $P:$RD/runs/$n/
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$n elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; bash runs/$n/cmd.sh > runs/$n/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
  local sp=$!; log "$n queued on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && { sleep 10; ev $n $it 0; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver28 started (PID $$)"
until ssh $P "test -f ~/$RD/runs/mgate_demos/o05/summary.json"; do sleep 60; done
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgd1c ~/$RD/runs/hgate_demos"; ssh $P "test -f ~/$RD/runs/hgd1c/ckpt_00500.pt" || rsync -aq runs/hgd1c/ckpt_00500.pt $P:$RD/runs/hgd1c/
ssh $P "test -d ~/$RD/runs/hgate_demos/dive05" || rsync -aq runs/hgate_demos/dive05 $P:$RD/runs/hgate_demos/
run_remote hgd4 500 "300" || { log "hgd4 failed"; exit 1; }
ev hgd4 300 0; ev hgd4 500 1
run_remote hgd4c 400 "200" || { log "hgd4c failed"; exit 1; }
ev hgd4c 200 0; ev hgd4c 400 1
nice $PY -u scripts/action_smoothness.py runs/hgd4/ckpt_00500.pt runs/hgd4c/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter28.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgd1c hgd3c hgd4 hgd4c --json $D/report_dive4.json --md $D/report_dive4.md >> $D/driver28.log 2>&1
$PY - > $D/dive_rates4.md <<'PY'
import json, collections
r = collections.defaultdict(list)
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] == "hgdive" and any(x in d["checkpoint"] for x in ("hgd1c/ckpt_00500", "hgd3c", "hgd4")):
        r[d["checkpoint"]].append(d)
print("| checkpoint | hgdive set success | dive gates passed | climb gates passed |\n|---|---|---|---|")
for k, v in sorted(r.items()):
    m = lambda f: sum(f(x) for x in v) / len(v)
    print(f"| `{k}` | {100 * m(lambda x: x['success_rate']):.1f} | {100 * m(lambda x: x['hgate']['dive']['rate']):.1f} | {100 * m(lambda x: x['hgate']['climb']['rate']):.1f} |")
PY
touch $D/ALL_DONE_28; log "done"
