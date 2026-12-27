#!/bin/bash
# driver36 (26 Dec 2026), Studio + M1 Max + M1 Pro: hgm5d (k_smooth 0.7, M1 Max) and hgm5e (k_smooth 1.0, M1 Pro, under its lock) in
# parallel, both from hgm5c 300 with hgu2c's mix and calm rewards, 300 iterations. Evaluates 200/300 of each (all sets), chatter;
# report_hgm5de.md. Posts nothing by itself (the agent decides on STUDENT TEACHER lines).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals36
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver36.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals36/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals36.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals36.log 2>&1
  touch $D/evals36/${n}_$it.done; log "done $c"; }
log "driver36 started (PID $$)"
for H in $X $P; do
  rsync -aq --exclude __pycache__ dronerl scripts $H:$RD/
  ssh $H "mkdir -p ~/$RD/runs/hgm5c ~/$RD/runs/hgm5d ~/$RD/runs/hgm5e ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5c/ckpt_00300.pt $H:$RD/runs/hgm5c/
  ssh $H "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $H:$RD/runs/mgate_demos/
done
rsync -aq runs/hgm5d/cmd.sh $X:$RD/runs/hgm5d/; rsync -aq runs/hgm5e/cmd.sh $P:$RD/runs/hgm5e/
ssh $X "cd ~/$RD && bash runs/hgm5d/cmd.sh > runs/hgm5d/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5e elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5e/cmd.sh > runs/hgm5e/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5d started on the M1 Max, hgm5e queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5d; pull $P hgm5e
  for n in hgm5d hgm5e; do [ -f runs/$n/ckpt_00200.pt ] && { sleep 10; ev $n 200; }; done
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5d/ckpt_00300.pt ] && ev hgm5d 300; }
  sleep 180
done
pull $X hgm5d; pull $P hgm5e; log "both finished: hgm5d $(ls runs/hgm5d | grep -c ckpt_), hgm5e $(ls runs/hgm5e | grep -c ckpt_) checkpoints"
for n in hgm5d hgm5e; do [ -f runs/$n/ckpt_00300.pt ] && { ev $n 200; ev $n 300; } || log "$n failed"; done
nice $PY -u scripts/action_smoothness.py runs/hgm5d/ckpt_00200.pt runs/hgm5d/ckpt_00300.pt runs/hgm5e/ckpt_00200.pt runs/hgm5e/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter36.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgu2c hgm5 hgm5c hgm5d hgm5e --json $D/report_hgm5de.json --md $D/report_hgm5de.md >> $D/driver36.log 2>&1
touch $D/ALL_DONE_36; log "done"
