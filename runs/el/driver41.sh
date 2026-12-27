#!/bin/bash
# driver41 (26 Dec 2026), Studio + both laptops: hgm5l (hgm5k 300, k_smooth 0.8, lr 7e-5, M1 Max) and hgm5m (plain hgm5k continuation, M1 Pro under
# its lock), 300 iterations each; evaluates 200/300 of each on all sets, chatter; report_hgm5lm.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals41
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver41.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals41/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals41.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals41.log 2>&1
  touch $D/evals41/${n}_$it.done; log "done $c"; }
log "driver41 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/; rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $X "mkdir -p ~/$RD/runs/hgm5k ~/$RD/runs/hgm5l"; rsync -aq runs/hgm5k/ckpt_00300.pt $X:$RD/runs/hgm5k/; rsync -aq runs/hgm5l/cmd.sh $X:$RD/runs/hgm5l/
ssh $P "mkdir -p ~/$RD/runs/hgm5k ~/$RD/runs/hgm5m ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5k/ckpt_00300.pt $P:$RD/runs/hgm5k/; rsync -aq runs/hgm5m/cmd.sh $P:$RD/runs/hgm5m/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $X "cd ~/$RD && bash runs/hgm5l/cmd.sh > runs/hgm5l/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5m elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5m/cmd.sh > runs/hgm5m/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5l started on the M1 Max, hgm5m queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5l; pull $P hgm5m
  [ -f runs/hgm5l/ckpt_00200.pt ] && { sleep 10; ev hgm5l 200; }
  [ -f runs/hgm5m/ckpt_00200.pt ] && { sleep 10; ev hgm5m 200; }
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5l/ckpt_00300.pt ] && ev hgm5l 300; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgm5m/ckpt_00300.pt ] && ev hgm5m 300; }
  sleep 180
done
pull $X hgm5l; pull $P hgm5m; log "both finished: hgm5l $(ls runs/hgm5l | grep -c ckpt_), hgm5m $(ls runs/hgm5m | grep -c ckpt_) checkpoints"
[ -f runs/hgm5l/ckpt_00300.pt ] && { ev hgm5l 200; ev hgm5l 300; } || log "hgm5l failed"
[ -f runs/hgm5m/ckpt_00300.pt ] && { ev hgm5m 200; ev hgm5m 300; } || log "hgm5m failed"
nice $PY -u scripts/action_smoothness.py runs/hgm5l/ckpt_00200.pt runs/hgm5l/ckpt_00300.pt runs/hgm5m/ckpt_00200.pt runs/hgm5m/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter41.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm5j hgm5k hgm5l hgm5m --json $D/report_hgm5lm.json --md $D/report_hgm5lm.md >> $D/driver41.log 2>&1
touch $D/ALL_DONE_41; log "done"
