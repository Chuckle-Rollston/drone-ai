#!/bin/bash
# p2.sh: part of the overnight driver (Studio): phase 1 waits -> one-machine evaluation -> pick -> phase 2 (Studio + M1 Max) -> evaluation -> final pick.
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

W=$(cat runs/fs1/W1); ARM=$(cat runs/fs1/ARM1); PUSH=$(cat runs/fs1/PUSH1)
# ---------------- phase 2: consolidation here (fs2a), speed push on the M1 Max (fs2b), both from the winner
mkdir -p runs/fs2_base; cp $W runs/fs2_base/start.pt
scp -q runs/fs2_base/start.pt $MH:drone-ai-remote/fast/runs/fs_base/fs2_start.pt
scp -q runs/fs1/train_arm.sh $MH:drone-ai-remote/fast/runs/fs1/train_arm.sh
ssh $MH "cd ~/drone-ai-remote/fast && (ITERS=800 DECAY=400 RESET=0.15 FSTD=0.1 LRMAX=2e-4 nohup bash runs/fs1/train_arm.sh fs2b runs/fs_base/fs2_start.pt 112 mps '$PUSH' > runs/fs2b.log 2>&1 < /dev/null &)"
echo fs2b > runs/fs1/m1max_runs
ITERS=800 DECAY=100 RESET=0.12 FSTD=0.08 LRMAX=2e-4 OLD=0.5 bash runs/fs1/train_arm.sh fs2a runs/fs2_base/start.pt 111 mps "$ARM" > runs/fs2a.log 2>&1
log "fs2a done; waiting for fs2b"
DEAD2=$(date -j -f '%Y-%m-%d %H:%M' "$(date +%Y-%m-%d) 07:45" +%s)
while m1_running fs2b && [ $(date +%s) -lt $DEAD2 ]; do sleep 120; done
rsync -az --exclude src $MH:drone-ai-remote/fast/runs/fs2b runs/ 2>/dev/null
log "phase 2 over"

