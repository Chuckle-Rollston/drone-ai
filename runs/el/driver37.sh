#!/bin/bash
# driver37 (26 Dec 2026), Studio + M1 Max + M1 Pro: hgm5f (k_smooth 0.7, M1 Max) and hgm5g (k_smooth 0.5, M1 Pro, under its lock) in
# parallel, both from hgm5d 300 with hgu2c's mix and calm rewards, 300 iterations. Evaluates 200/300 of each (all sets), chatter;
# report_hgm5fe.md. Posts nothing by itself (the agent decides on STUDENT TEACHER lines).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals37
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver37.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals37/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals37.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals37.log 2>&1
  touch $D/evals37/${n}_$it.done; log "done $c"; }
log "driver37 started (PID $$)"
for H in $X $P; do
  rsync -aq --exclude __pycache__ dronerl scripts $H:$RD/
  ssh $H "mkdir -p ~/$RD/runs/hgm5d ~/$RD/runs/hgm5f ~/$RD/runs/hgm5g ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5d/ckpt_00300.pt $H:$RD/runs/hgm5d/
  ssh $H "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $H:$RD/runs/mgate_demos/
done
rsync -aq runs/hgm5f/cmd.sh $X:$RD/runs/hgm5f/; rsync -aq runs/hgm5g/cmd.sh $P:$RD/runs/hgm5g/
ssh $X "cd ~/$RD && bash runs/hgm5f/cmd.sh > runs/hgm5f/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5g elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5g/cmd.sh > runs/hgm5g/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5f started on the M1 Max, hgm5g queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5f; pull $P hgm5g
  for n in hgm5f hgm5g; do [ -f runs/$n/ckpt_00200.pt ] && { sleep 10; ev $n 200; }; done
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5f/ckpt_00300.pt ] && ev hgm5f 300; }
  sleep 180
done
pull $X hgm5f; pull $P hgm5g; log "both finished: hgm5f $(ls runs/hgm5f | grep -c ckpt_), hgm5g $(ls runs/hgm5g | grep -c ckpt_) checkpoints"
for n in hgm5f hgm5g; do [ -f runs/$n/ckpt_00300.pt ] && { ev $n 200; ev $n 300; } || log "$n failed"; done
nice $PY -u scripts/action_smoothness.py runs/hgm5f/ckpt_00200.pt runs/hgm5f/ckpt_00300.pt runs/hgm5g/ckpt_00200.pt runs/hgm5g/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter37.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgu2c hgm5c hgm5d hgm5f hgm5g --json $D/report_hgm5fe.json --md $D/report_hgm5fe.md >> $D/driver37.log 2>&1
touch $D/ALL_DONE_37; log "done"
