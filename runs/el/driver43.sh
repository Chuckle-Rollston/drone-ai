#!/bin/bash
# driver43 (27 Dec 2026), Studio + M1 Pro only (the M1 Max now belongs to the safety agent): hgm5p (polish of hgm5n 300, 300 iterations)
# under the M1 Pro lock; evaluates 200/300, chatter; report_hgm5p.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals43
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver43.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals43/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals43.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals43.log 2>&1
  touch $D/evals43/${n}_$it.done; log "done $c"; }
log "driver43 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgm5n ~/$RD/runs/hgm5p ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5n/ckpt_00300.pt $P:$RD/runs/hgm5n/; rsync -aq runs/hgm5p/cmd.sh $P:$RD/runs/hgm5p/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5p elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5p/cmd.sh > runs/hgm5p/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5p queued on the M1 Pro"
while kill -0 $sp 2>/dev/null; do
  pull $P hgm5p
  [ -f runs/hgm5p/ckpt_00200.pt ] && { sleep 10; ev hgm5p 200; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgm5p/ckpt_00300.pt ] && ev hgm5p 300; }
  sleep 180
done
pull $P hgm5p; log "finished: hgm5p $(ls runs/hgm5p | grep -c ckpt_) checkpoints"
[ -f runs/hgm5p/ckpt_00300.pt ] && { ev hgm5p 200; ev hgm5p 300; } || log "hgm5p failed"
nice $PY -u scripts/action_smoothness.py runs/hgm5p/ckpt_00200.pt runs/hgm5p/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter43.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm5l hgm5n hgm5p --json $D/report_hgm5p.json --md $D/report_hgm5p.md >> $D/driver43.log 2>&1
touch $D/ALL_DONE_43; log "done"
