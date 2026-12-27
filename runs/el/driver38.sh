#!/bin/bash
# driver38 (26 Dec 2026), Studio + M1 Max + M1 Pro: hgm5h (final std 0.08, M1 Max) and hgm5i (final std 0.06, M1 Pro, under its lock) in
# parallel, both from hgm5f 300 with hgu2c's mix and calm rewards, 300 iterations. Evaluates 200/300 of each (all sets), chatter;
# report_hgm5he.md. Posts nothing by itself (the agent decides on STUDENT TEACHER lines).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; EV=results/elements/eval_studio_v2.jsonl; B=runs/el2c/ckpt_00600.pt
X=charles@Noahs-MacBook-Pro.local; P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
mkdir -p $D/evals38
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver38.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $1:$RD/runs/$2/ runs/$2/ 2>/dev/null; }
ev() { local n=$1 it=$2 c=runs/$1/ckpt_00$2.pt
  [ -f $D/evals38/${n}_$it.done ] && return 0
  log "evaluating $c"
  nice $PY -u scripts/elem_eval.py $c --sets movers movers_hard mgate mgate_hard hgate2 everything2 ldl hard mloop hairpin --seeds 11 12 --out $EV >> $D/evals38.log 2>&1
  [ -f results/gen/el_studio_${n}_ckpt_00$it.json ] || nice $PY -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/el_studio_${n}_ckpt_00$it.json >> $D/evals38.log 2>&1
  touch $D/evals38/${n}_$it.done; log "done $c"; }
log "driver38 started (PID $$)"
for H in $X $P; do
  rsync -aq --exclude __pycache__ dronerl scripts $H:$RD/
  ssh $H "mkdir -p ~/$RD/runs/hgm5f ~/$RD/runs/hgm5h ~/$RD/runs/hgm5i ~/$RD/runs/mgate_demos"; rsync -aq runs/hgm5f/ckpt_00300.pt $H:$RD/runs/hgm5f/
  ssh $H "test -d ~/$RD/runs/mgate_demos/o05" || rsync -aq runs/mgate_demos/o05 $H:$RD/runs/mgate_demos/
done
rsync -aq runs/hgm5h/cmd.sh $X:$RD/runs/hgm5h/; rsync -aq runs/hgm5i/cmd.sh $P:$RD/runs/hgm5i/
ssh $X "cd ~/$RD && bash runs/hgm5h/cmd.sh > runs/hgm5h/train.log 2>&1" & sx=$!
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'hgm5i elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/hgm5i/cmd.sh > runs/hgm5i/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "hgm5h started on the M1 Max, hgm5i queued on the M1 Pro"
while kill -0 $sx 2>/dev/null || kill -0 $sp 2>/dev/null; do
  pull $X hgm5h; pull $P hgm5i
  for n in hgm5h hgm5i; do [ -f runs/$n/ckpt_00200.pt ] && { sleep 10; ev $n 200; }; done
  kill -0 $sx 2>/dev/null || { [ -f runs/hgm5h/ckpt_00300.pt ] && ev hgm5h 300; }
  sleep 180
done
pull $X hgm5h; pull $P hgm5i; log "both finished: hgm5h $(ls runs/hgm5h | grep -c ckpt_), hgm5i $(ls runs/hgm5i | grep -c ckpt_) checkpoints"
for n in hgm5h hgm5i; do [ -f runs/$n/ckpt_00300.pt ] && { ev $n 200; ev $n 300; } || log "$n failed"; done
nice $PY -u scripts/action_smoothness.py runs/hgm5h/ckpt_00200.pt runs/hgm5h/ckpt_00300.pt runs/hgm5i/ckpt_00200.pt runs/hgm5i/ckpt_00300.pt --out results/elements/smoothness.jsonl >> $D/chatter38.log 2>&1
$PY scripts/elem_report.py --v2 --evals $EV --base $B --runs hgu2c hgm5d hgm5f hgm5h hgm5i --json $D/report_hgm5he.json --md $D/report_hgm5he.md >> $D/driver38.log 2>&1
touch $D/ALL_DONE_38; log "done"
