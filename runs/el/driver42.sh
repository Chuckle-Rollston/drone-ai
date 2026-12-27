#!/bin/bash
# driver42 (26 Dec 2026), Studio + both laptops: hgm5n (hgm5l 300, more static elements / fewer sliding courses, M1 Max) and hgm5o (hgm5l 300, old 0.55,
# M1 Pro under its lock), 300 iterations each; evaluates 200/300, chatter; report_hgm5no.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals42
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver42.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals42/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals42.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals42.log 2>&1
  touch $D/evals42/${n}_$it.done; log "done $c"; }
log "driver42 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/; rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $X "mkdir -p ~/$RD/runs/hgm5l ~/$RD/runs/hgm5n"; rsync -aq runs/hgm5l/ckpt_00300.pt $X:$RD/runs/hgm5l/; rsync -aq runs/hgm5n/cmd.sh $X:$RD/runs/hgm5n/
ssh $P "mkdir -p ~/$RD/runs/hgm5l ~/$RD/runs/hgm5o ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5l/ckpt_00300.pt $P:$RD/runs/hgm5l/; rsync -aq runs/hgm5o/cmd.sh $P:$RD/runs/hgm5o/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $X "cd ~/$RD && bash runs/hgm5n/cmd.sh > runs/hgm5n/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5o elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5o/cmd.sh > runs/hgm5o/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5n started on the M1 Max, hgm5o queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5n; pull $P hgm5o
  [ -f runs/hgm5n/ckpt_00200.pt ] && { sleep 10; ev hgm5n 200; }
  [ -f runs/hgm5o/ckpt_00200.pt ] && { sleep 10; ev hgm5o 200; }
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5n/ckpt_00300.pt ] && ev hgm5n 300; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgm5o/ckpt_00300.pt ] && ev hgm5o 300; }
  sleep 180
done
pull $X hgm5n; pull $P hgm5o; log "both finished: hgm5n $(ls runs/hgm5n | grep -c ckpt_), hgm5o $(ls runs/hgm5o | grep -c ckpt_) checkpoints"
[ -f runs/hgm5n/ckpt_00300.pt ] && { ev hgm5n 200; ev hgm5n 300; } || log "hgm5n failed"
[ -f runs/hgm5o/ckpt_00300.pt ] && { ev hgm5o 200; ev hgm5o 300; } || log "hgm5o failed"
nice $PY -u scripts/action_smoothness.py runs/hgm5n/ckpt_00200.pt runs/hgm5n/ckpt_00300.pt runs/hgm5o/ckpt_00200.pt runs/hgm5o/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter42.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgm5k hgm5l hgm5n hgm5o --json $D/report_hgm5no.json --md $D/report_hgm5no.md >> $D/driver42.log 2>&1
touch $D/ALL_DONE_42; log "done"
