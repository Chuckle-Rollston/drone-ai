#!/bin/bash
# driver35 (26 Dec 2026), Studio + M1 Pro: hgu3 (continuation of hgu2c 300, 600 iterations, calm + smooth, sliding-gate push) on the M1 Pro
# once hgm6 has released the M1 Pro lock; evaluates 300/600 (all sets) and 400/500 (moving and sliding sets), chatter at 300/400/500/600;
# report_hgu3.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals35
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver35.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$1/ runs/$1/ 2>/dev/null; }
ev() { local n=$1 it=$2 sets=$3 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals35/${n}_$it.done ] && return 0
  log "evaluating $c ($sets)"
  nice $PY -u scripts/elem_eval.py $c --sets $sets --seeds 11 12 --out $EV >> $D/evals35.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals35.log 2>&1
  touch $D/evals35/${n}_$it.done; log "done $c"; }
S="movers movers_hard mgate mgate_hard everything2"
F="movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin"
log "driver35 started (PID $$)"
until [ -f runs/hgu2c/ckpt_00300.pt ]; do sleep 60; done
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgu3 ~/$RD/runs/hgu2c ~/$RD/runs/mgate_demos"; rsync -aq runs/hgu3/cmd.sh $P:$RD/runs/hgu3/; rsync -aq runs/hgu2c/ckpt_00300.pt $P:$RD/runs/hgu2c/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgu3 elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgu3/cmd.sh > runs/hgu3/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" &
sp=$!; log "hgu3 queued on the M1 Pro"
while kill -0 $sp 2>/dev/null; do pull hgu3; [ -f runs/hgu3/ckpt_00300.pt ] && { sleep 10; ev hgu3 300 "$F"; }; [ -f runs/hgu3/ckpt_00400.pt ] && ev hgu3 400 "$S"; [ -f runs/hgu3/ckpt_00500.pt ] && ev hgu3 500 "$S"; sleep 180; done
pull hgu3; log "hgu3 finished: $(ls runs/hgu3 | grep -c ckpt_) checkpoints"
[ -f runs/hgu3/ckpt_00600.pt ] || { log "hgu3 failed"; exit 1; }
ev hgu3 300 "$F"; ev hgu3 400 "$S"; ev hgu3 500 "$S"; ev hgu3 600 "$F"
nice $PY -u scripts/action_smoothness.py runs/hgu3/ckpt_00300.pt runs/hgu3/ckpt_00400.pt runs/hgu3/ckpt_00500.pt runs/hgu3/ckpt_00600.pt --out results/elements/smoothness.jsonl >> $D/chatter35.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgd4c hgu2c hgm5 hgu3 --json $D/report_hgu3.json --md $D/report_hgu3.md >> $D/driver35.log 2>&1
touch $D/ALL_DONE_35; log "done"
