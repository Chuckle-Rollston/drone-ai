#!/bin/bash
# driver31 (26 Dec 2026), Studio + M1 Pro: hgu1 (400) on the M1 Pro once driver27 (hgm4b, hgm4bc) has finished training there and a hgm
# sliding-gate teacher passes the full rule with chatter <= 0.05 (pick_hgu1_base.py, after driver26 and driver29 have reported).
# Evaluates hgu1 200/400 (all sets), chatter; report_hgu1.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals31
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver31.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals31/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals31.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals31.log 2>&1
  touch $D/evals31/${n}_$it.done; log "done $c"; }
F="movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin hgdive"
log "driver31 started (PID $$)"
until [ -f $D/ALL_DONE_26 ] || grep -q failed $D/driver26.log; do sleep 120; done
BASE=$($PY runs/el/pick_hgu1_base.py)
if [ -z "$BASE" ]; then
  log "no hgm teacher passes yet; waiting for driver29 (hgm5)"
  until [ -f $D/ALL_DONE_29 ] || grep -q failed $D/driver29.log; do sleep 120; done
  BASE=$($PY runs/el/pick_hgu1_base.py)
fi
[ -n "$BASE" ] || { log "no hgm teacher passes the full rule with chatter <= 0.05: hgu1 not run (failed)"; exit 1; }
log "hgu1 base: $BASE"
until [ -f $D/ALL_DONE_27 ] || grep -q failed $D/driver27.log || grep -q "hgm4bc finished" $D/driver27.log; do sleep 120; done
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgu1 ~/$RD/$(dirname $BASE)"; rsync -aq runs/hgu1/cmd.sh $P:$RD/runs/hgu1/; rsync -aq $BASE $P:$RD/$BASE
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgu1 elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 BASE=$BASE bash runs/hgu1/cmd.sh > runs/hgu1/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
sp=$!; log "hgu1 queued on the M1 Pro"
while kill -0 $sp 2>/dev/null; do pull hgu1; [ -f runs/hgu1/ckpt_00200.pt ] && { sleep 10; ev hgu1 200 "$F"; }; sleep 180; done
pull hgu1; log "hgu1 finished: $(ls runs/hgu1 | grep -c ckpt_) checkpoints"
[ -f runs/hgu1/ckpt_00400.pt ] || { log "hgu1 failed"; exit 1; }
ev hgu1 200 "$F"; ev hgu1 400 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgu1/ckpt_00200.pt runs/hgu1/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter31.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgd4c hgm4c hgm5 hgu1 --json $D/report_hgu1.json --md $D/report_hgu1.md >> $D/driver31.log 2>&1
touch $D/ALL_DONE_31; log "done"
