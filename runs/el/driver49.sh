#!/bin/bash
# driver49 (27 Dec 2026), Studio + M1 Pro: sf3f (long moving-obstacle run from sf3e 400, 1200 iterations) on the M1 Pro under the lock.
# Checks at 300 / 600 / 900 / 1200 on the Studio: s = 1, seed 11, movers_hard movers ldl mloop level -> results/safety/sweep_sf3f_checks.jsonl.
# Stop rule (main): movers_hard at s = 1 still <= 67 at ckpt 600 -> stop the run (keep its checkpoints). Then a full sweep (as the sf3
# baseline) of the checked checkpoint with the best movers_hard + movers.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
D=runs/el; PY=.venv/bin/python; OUT=results/safety/sweep_sf3_studio.jsonl; CH=results/safety/sweep_sf3f_checks.jsonl
P=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2; R=sf3f
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
log() { echo "$(date '+%d %H:%M:%S') $*" >> $D/driver49.log; }
pull() { rsync -aq --include='ckpt_*.pt' --include='metrics.jsonl' --include='train.log' --exclude='*' $P:$RD/runs/$R/ runs/$R/ 2>/dev/null; }
mh() { python3 -c "
import json,sys
v=[json.loads(l) for l in open('$CH')]
v=[r for r in v if r['checkpoint'].endswith('ckpt_$1.pt') and r['set']=='$2' and r['s']==1.0]
print(round(100*v[-1]['success_rate'],1) if v else -1)"; }
check() { local it=$(printf %05d $1); [ -f $D/evals49/$1.done ] && return 0; log "checking ckpt $it"
  nice $PY -u scripts/safety_sweep.py runs/$R/ckpt_$it.pt --s 1 --sets movers_hard movers ldl mloop level --seeds 11 --out $CH >> $D/evals49.log 2>&1
  touch $D/evals49/$1.done; log "ckpt $it s=1: movers_hard $(mh $it movers_hard) movers $(mh $it movers) ldl $(mh $it ldl) mloop $(mh $it mloop)"; }
mkdir -p $D/evals49; log "driver49 started (PID $$)"
rsync -aq --exclude __pycache__ dronerl scripts $P:$RD/; rsync -aq runs/sf3f/cmd.sh $P:$RD/runs/sf3f/ 2>/dev/null || { ssh $P "mkdir -p ~/$RD/runs/sf3f"; rsync -aq runs/sf3f/cmd.sh $P:$RD/runs/sf3f/; }
ssh $P "test -f ~/$RD/runs/sf3e/ckpt_00400.pt" || { ssh $P "mkdir -p ~/$RD/runs/sf3e"; rsync -aq runs/sf3e/ckpt_00400.pt $P:$RD/runs/sf3e/; }
ssh $P "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'sf3f elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner; ENVS=2048 RSS=13 BANK=4096 CHUNK=256 bash runs/sf3f/cmd.sh > runs/sf3f/train.log 2>&1; rm -rf ~/drone-ai-remote/.m1pro_lock" & sp=$!
log "sf3f started on the M1 Pro"
while kill -0 $sp 2>/dev/null; do
  pull
  for it in 300 600 900 1200; do f=runs/$R/ckpt_$(printf %05d $it).pt; [ -f $f ] && { sleep 10; check $it; }; done
  if [ -f $D/evals49/600.done ] && [ ! -f $D/evals49/rule.done ]; then
    touch $D/evals49/rule.done; v=$(mh 00600 movers_hard)
    if python3 -c "import sys; sys.exit(0 if 0 <= $v <= 67 else 1)"; then
      log "stop rule: movers_hard at 600 = $v <= 67 -> stopping sf3f"; touch runs/$R/STOPPED
      ssh $P "pkill -f 'name sf3f'"; sleep 30; ssh $P "rm -rf ~/drone-ai-remote/.m1pro_lock"
    else log "stop rule: movers_hard at 600 = $v > 67 -> continue"; fi
  fi
  sleep 180
done
pull; log "sf3f ended: $(ls runs/$R | grep -c ckpt_) checkpoints"
for it in 300 600 900 1200; do [ -f runs/$R/ckpt_$(printf %05d $it).pt ] && check $it; done
best=$(python3 -c "
import json
v=[json.loads(l) for l in open('$CH') if '$R/' in l]
sc={}
for r in v:
    if r['set'] in ('movers_hard','movers') and r['s']==1.0: sc[r['checkpoint']]=sc.get(r['checkpoint'],0)+r['success_rate']
print(max(sc,key=sc.get) if sc else '')")
log "best checked checkpoint: $best; full sweep"
[ -n "$best" ] && nice $PY -u scripts/safety_sweep.py $best --s 0 1 --sets $SETS --seeds 11 12 --out $OUT >> $D/evals49.log 2>&1
touch $D/ALL_DONE_49; log "done"
