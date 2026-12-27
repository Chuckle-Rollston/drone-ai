#!/bin/bash
# driver40 (26 Dec 2026), Studio + both laptops: hgm5k (continuation of hgm5j 300, 300 iterations, M1 Max) and hgu5 (hgu4 400 with
# hgm4-strength oracle imitation, 400 iterations, M1 Pro under its lock) in parallel. Evaluates hgm5k 200/300 and hgu5 200/400 (all
# sets), chatter; report_hgm5k_hgu5.md.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals40
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver40.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals40/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals40.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals40.log 2>&1
  touch $D/evals40/${n}_$it.done; log "done $c"; }
log "driver40 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $X:$RD/; rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/
ssh $X "mkdir -p ~/$RD/runs/hgm5j ~/$RD/runs/hgm5k"; rsync -aq runs/hgm5j/ckpt_00300.pt $X:$RD/runs/hgm5j/; rsync -aq runs/hgm5k/cmd.sh $X:$RD/runs/hgm5k/
ssh $P "mkdir -p ~/$RD/runs/hgu4 ~/$RD/runs/hgu5 ~/$RD/runs/mgate_demos"; rsync -aq runs/hgu4/ckpt_00400.pt $P:$RD/runs/hgu4/; rsync -aq runs/hgu5/cmd.sh $P:$RD/runs/hgu5/
ssh $P "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $P:$RD/runs/mgate_demos/
ssh $X "cd ~/$RD && bash runs/hgm5k/cmd.sh > runs/hgm5k/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgu5 elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgu5/cmd.sh > runs/hgu5/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5k started on the M1 Max, hgu5 queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5k; pull $P hgu5
  [ -f runs/hgm5k/ckpt_00200.pt ] && { sleep 10; ev hgm5k 200; }
  [ -f runs/hgu5/ckpt_00200.pt ] && { sleep 10; ev hgu5 200; }
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5k/ckpt_00300.pt ] && ev hgm5k 300; }
  kill -0 $sp 2>/dev/null || { [ -f runs/hgu5/ckpt_00400.pt ] && ev hgu5 400; }
  sleep 180
done
pull $X hgm5k; pull $P hgu5; log "both finished: hgm5k $(ls runs/hgm5k | grep -c ckpt_), hgu5 $(ls runs/hgu5 | grep -c ckpt_) checkpoints"
[ -f runs/hgm5k/ckpt_00300.pt ] && { ev hgm5k 200; ev hgm5k 300; } || log "hgm5k failed"
[ -f runs/hgu5/ckpt_00400.pt ] && { ev hgu5 200; ev hgu5 400; } || log "hgu5 failed"
nice $PY -u scripts/action_smoothness.py runs/hgm5k/ckpt_00200.pt runs/hgm5k/ckpt_00300.pt runs/hgu5/ckpt_00200.pt runs/hgu5/ckpt_00400.pt --out results/elements/smoothness.jsonl >> $D/chatter40.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgu4 hgm5j hgm5k hgu5 --json $D/report_hgm5k_hgu5.json --md $D/report_hgm5k_hgu5.md >> $D/driver40.log 2>&1
touch $D/ALL_DONE_40; log "done"
