#!/bin/bash
# driver19 (25 Dec 2026), Studio + M1 Pro: dives. Waits for the dive05 recording, builds runs/hgate_demos/mixdive (dive05 + d05, links),
# copies it and the code to the M1 Pro, runs hgd1 then hgd1c there under the M1 Pro lock. Evaluates hgc1d 500 (baseline) and hgd1 300/500,
# hgd1c 300/400/500 on hgdive + hgate2 + everything2 + ldl + old_hard/gen2 (full element sets at hgd1c 500), chatter at hgd1c 500;
# report_dive.md (+ hgdive numbers in dive_rates.md).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals19
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver19.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
alive() { ssh -o ConnectTimeout=10 $P "pgrep -f 'train.py --name $1 |runs/$1/cmd.sh' >/dev/null"; }
ev() { local n=$1 it=$2 full=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals19/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets hgdive hgate2 everything2 ldl $( [ "$full" = 1 ] && echo mgate movers hard mloop hairpin ) --seeds 11 12 --out $EV >> $D/evals19.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals19.log 2>&1
  touch $D/evals19/${n}_$it.done; log "done $c"; }
run_remote() { local n=$1 L=$2
  ssh $P "mkdir -p ~/$RD/runs/$n"; rsync -aq runs/$n/cmd.sh $P:$RD/runs/$n/
  ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo '$n elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; bash runs/$n/cmd.sh > runs/$n/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
  local sp=$!; log "$n started on the M1 Pro"
  while kill -0 $sp 2>/dev/null; do pull $n; for it in $3; do [ -f runs/$n/ckpt_00$it.pt ] && [ $it != $L ] && { sleep 10; ev $n $it 0; }; done; sleep 180; done
  pull $n; log "$n finished: $(ls runs/$n | grep -c ckpt_) checkpoints"
  [ -f runs/$n/ckpt_00$L.pt ]; }
log "driver19 started (PID $$)"
ev hgc1d 500 0
until [ -f $D/DIVE05_DONE ]; do sleep 60; done
log "dive05: $(tail -1 $D/record_dive05.log)"
mkdir -p runs/hgate_demos/mixdive
for f in runs/hgate_demos/dive05/*.npz runs/hgate_demos/d05/*.npz; do ln -sf ../$(basename $(dirname $f))/$(basename $f) runs/hgate_demos/mixdive/$(basename $f); done
log "mixdive: $(ls runs/hgate_demos/mixdive | wc -l) flights"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/ && rsync -aqL runs/hgate_demos/mixdive $P:$RD/runs/hgate_demos/
ssh $P "test -f ~/$RD/runs/hgc1d/ckpt_00500.pt" || { ssh $P "mkdir -p ~/$RD/runs/hgc1d"; rsync -a runs/hgc1d/ckpt_00500.pt $P:$RD/runs/hgc1d/; }
run_remote hgd1 500 "300" || { log "hgd1 failed"; exit 1; }
ev hgd1 300 0; ev hgd1 500 0
run_remote hgd1c 500 "300 400" || { log "hgd1c failed"; exit 1; }
ev hgd1c 300 0; ev hgd1c 400 0; ev hgd1c 500 1
nice $PY -u scripts/action_smoothness.py runs/hgd1c/ckpt_00500.pt --out results/elements/smoothness.jsonl >> $D/chatter19.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgc1d hgd1 hgd1c --json $D/report_dive.json --md $D/report_dive.md >> $D/driver19.log 2>&1
$PY - >> $D/dive_rates.md <<'PY'
import json, collections
r = collections.defaultdict(list)
for l in open("results/elements/eval_studio_v2.jsonl"):
    d = json.loads(l)
    if d["set"] == "hgdive" and any(x in d["checkpoint"] for x in ("hgc1d", "hgd1")):
        r[d["checkpoint"]].append(d)
print("| checkpoint | hgdive set success | dive gates passed | climb gates passed |\n|---|---|---|---|")
for k, v in sorted(r.items()):
    m = lambda f: sum(f(x) for x in v) / len(v)
    print(f"| `{k}` | {100 * m(lambda x: x['success_rate']):.1f} | {100 * m(lambda x: x['hgate']['dive']['rate']):.1f} | {100 * m(lambda x: x['hgate']['climb']['rate']):.1f} |")
PY
touch $D/ALL_DONE_19; log "done"
