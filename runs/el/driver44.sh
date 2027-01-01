#!/bin/bash
# driver44 (27 Dec 2026), Studio + M1 Pro only: hgm5q (hgm5p 300 with k_smooth 0.9, 300 iterations) under the lock; evaluates 200/300, chatter; report_hgm5q.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals44
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver44.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals44/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals44.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals44.log 2>&1
  touch $D/evals44/${n}_$it.done; log "done $c"; }
log "driver44 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $P "mkdir -p ~/$RD/runs/hgm5p ~/$RD/runs/hgm5q ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5p/ckpt_00300.pt $P:$RD/runs/hgm5p/; rsync -aq runs/hgm5q/cmd.sh $P:$RD/runs/hgm5q/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5q elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5q/cmd.sh > runs/hgm5q/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5q queued on the M1 Pro"
while kill -0 $sp 2>/dev/null; do
  pull $P hgm5q
  [ -f runs/hgm5q/ckpt_00200.pt ] && { sleep 10; ev hgm5q 200; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgm5q/ckpt_00300.pt ] && ev hgm5q 300; }
  sleep 180
done
pull $P hgm5q; log "finished: hgm5q $(ls runs/hgm5q | grep -c ckpt_) checkpoints"
[ -f runs/hgm5q/ckpt_00300.pt ] && { ev hgm5q 200; ev hgm5q 300; } || log "hgm5q failed"
nice $PY -u scripts/action_smoothness.py runs/hgm5q/ckpt_00200.pt runs/hgm5q/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter44.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm5n hgm5p hgm5q --json $D/report_hgm5q.json --md $D/report_hgm5q.md >> $D/driver44.log 2>&1
touch $D/ALL_DONE_44; log "done"
