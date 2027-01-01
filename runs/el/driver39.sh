#!/bin/bash
# driver39 (26 Dec 2026), Studio + both laptops: hgu4 (gentle continuation of hgu2c 300, 400 iterations, M1 Max) and hgm5j (hgm5h 300
# with more static elements, 300 iterations, M1 Pro under its lock) in parallel. Evaluates hgu4 200/400 and hgm5j 200/300 (all sets),
# chatter; report_hgu4_hgm5j.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals39
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver39.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals39/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals39.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals39.log 2>&1
  touch $D/evals39/${n}_$it.done; log "done $c"; }
log "driver39 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/; rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $X "mkdir -p ~/$RD/runs/hgu2c ~/$RD/runs/hgu4"; rsync -aq runs/hgu2c/ckpt_00300.pt $X:$RD/runs/hgu2c/; rsync -aq runs/hgu4/cmd.sh $X:$RD/runs/hgu4/
ssh $P "mkdir -p ~/$RD/runs/hgm5h ~/$RD/runs/hgm5j"; rsync -aq runs/hgm5h/ckpt_00300.pt $P:$RD/runs/hgm5h/; rsync -aq runs/hgm5j/cmd.sh $P:$RD/runs/hgm5j/
ssh $X "cd ~/$RD && bash runs/hgu4/cmd.sh > runs/hgu4/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5j elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5j/cmd.sh > runs/hgm5j/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgu4 started on the M1 Max, hgm5j queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgu4; pull $P hgm5j
  [ -f runs/hgu4/ckpt_00200.pt ] && { sleep 10; ev hgu4 200; }
  [ -f runs/hgm5j/ckpt_00200.pt ] && { sleep 10; ev hgm5j 200; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgm5j/ckpt_00300.pt ] && ev hgm5j 300; }
  kill -0 $sx 2>/dev/null || { [ -f runs/hgu4/ckpt_00400.pt ] && ev hgu4 400; }
  sleep 180
done
pull $X hgu4; pull $P hgm5j; log "both finished: hgu4 $(ls runs/hgu4 | grep -c ckpt_), hgm5j $(ls runs/hgm5j | grep -c ckpt_) checkpoints"
[ -f runs/hgu4/ckpt_00400.pt ] && { ev hgu4 200; ev hgu4 400; } || log "hgu4 failed"
[ -f runs/hgm5j/ckpt_00300.pt ] && { ev hgm5j 200; ev hgm5j 300; } || log "hgm5j failed"
nice $PY -u scripts/action_smoothness.py runs/hgu4/ckpt_00200.pt runs/hgu4/ckpt_00400.pt runs/hgm5j/ckpt_00200.pt runs/hgm5j/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter39.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgu2c hgm5f hgm5h hgu4 hgm5j --json $D/report_hgu4_hgm5j.json --md $D/report_hgu4_hgm5j.md >> $D/driver39.log 2>&1
touch $D/ALL_DONE_39; log "done"
