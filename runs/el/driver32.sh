#!/bin/bash
# driver32 (26 Dec 2026), Studio + M1 Pro: hgm6 (continuation of hgm5 400, oracle + horizontal-gate pilot imitation, 400 iterations) on the
# M1 Pro under the lock; evaluates 200/400 (all sets), chatter; report_hgm6.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals32
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver32.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals32/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals32.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals32.log 2>&1
  touch $D/evals32/${n}_$it.done; log "done $c"; }
F="movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin"
log "driver32 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgm6 ~/$RD/runs/hgm5 ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm6/cmd.sh $P:$RD/runs/hgm6/; rsync -aq runs/hgm5/ckpt_00400.pt $P:$RD/runs/hgm5/
ssh $P "test -d ~/$RD/runs/mgate_demos/mixhg" || rsync -aqL runs/mgate_demos/mixhg $P:$RD/runs/mgate_demos/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm6 elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm6/cmd.sh > runs/hgm6/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
sp=$!; log "hgm6 queued on the M1 Pro"
while kill -0 $sp 2>/dev/null; do pull hgm6; [ -f runs/hgm6/ckpt_00200.pt ] && { sleep 10; ev hgm6 200 "$F"; }; sleep 180; done
pull hgm6; log "hgm6 finished: $(ls runs/hgm6 | grep -c ckpt_) checkpoints"
[ -f runs/hgm6/ckpt_00400.pt ] || { log "hgm6 failed"; exit 1; }
ev hgm6 200 "$F"; ev hgm6 400 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgm6/ckpt_00200.pt runs/hgm6/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter32.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm4c hgm5 hgm6 --json $D/report_hgm6.json --md $D/report_hgm6.md >> $D/driver32.log 2>&1
touch $D/ALL_DONE_32; log "done"
