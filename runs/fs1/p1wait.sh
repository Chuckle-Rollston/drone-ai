#!/bin/bash
# p1wait.sh: part of the overnight driver (Studio): phase 1 waits -> one-machine evaluation -> pick -> phase 2 (Studio + M1 Max) -> evaluation -> final pick.
# Log: runs/fs1/driver.log. Decision rule (owner's brief): the FASTEST checkpoint (fast-set s per gate) whose success on the fast set
# and on old_hard stays within 5 points of the base (dv1c ckpt_00400), scripts/fast_pick.py.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
E=runs/fs1/eval_ck.sh
BASE=runs/fs_base/dv1c_00400.pt
MH=charles@Noahs-MacBook-Pro.local
EV=results/fast/eval_fs_studio.jsonl
log() { echo "$(date '+%d %H:%M:%S') $*"; }
done_fast() { grep -q "\"checkpoint\": \"$1\", \"set\": \"fast\", \"seed\": $2," $EV 2>/dev/null; }
fast() { for s in $2; do done_fast $1 $s || bash $E fast $1 $s; done; }
latest() { ls runs/$1/ckpt_*.pt 2>/dev/null | sort | tail -1; }
ck() { [ -f runs/$1/ckpt_$(printf %05d $2).pt ] && echo runs/$1/ckpt_$(printf %05d $2).pt; }
m1_running() { local r; r=$(ssh -o ConnectTimeout=20 $MH "pgrep -f 'train.py --name [${1:0:1}]${1:1} '" 2>/dev/null) && return 0; [ -z "$r" ] && ! ssh -o ConnectTimeout=20 $MH true 2>/dev/null && return 0; return 1; }   # unreachable counts as running

# ---------------- phase 1: wait (fs1a here, fs1b M1 Max, fs1c-e pod until ALL_DONE or the pod's stopAt 02:20)
log "phase 1: waiting for fs1a (PID 16857)"
while kill -0 16857 2>/dev/null; do sleep 60; done
log "fs1a done; base + fs1a evaluations while the others finish"
fast $BASE "11 12"; bash $E gen $BASE
for i in 600 900 1200; do c=$(ck fs1a $i); [ -n "$c" ] && fast $c 11; done
DEAD=$(date -j -f '%Y-%m-%d %H:%M' "$(date +%Y-%m-%d) 02:35" +%s 2>/dev/null); [ $DEAD -lt $(date +%s) ] || true
[ $(date +%H) -ge 12 ] && DEAD=$((DEAD + 86400))      # 02:35 tomorrow
while true; do
  m1=0; m1_running fs1b && m1=1
  pod=1; [ -f runs/fs1/POD_ALL_DONE ] && pod=0
  [ $m1 = 0 ] && [ $pod = 0 ] && break
  [ $(date +%s) -gt $DEAD ] && { log "deadline: m1=$m1 pod=$pod, using the latest synced checkpoints"; break; }
  sleep 120
done
rsync -az --exclude src $MH:drone-ai-remote/fast/runs/fs1b runs/ 2>/dev/null
sleep 30   # one more pod sync
log "phase 1 over: $(for n in fs1a fs1b fs1c fs1d fs1e; do echo -n "$n=$(latest $n) "; done)"

