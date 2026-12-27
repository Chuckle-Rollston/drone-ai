#!/bin/bash
# p2eval.sh: part of the overnight driver (Studio): phase 1 waits -> one-machine evaluation -> pick -> phase 2 (Studio + M1 Max) -> evaluation -> final pick.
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

W=$(cat runs/fs1/W1)
# ---------------- phase 2 evaluation and final pick
sleep 120
while pgrep -f 'train.py --name [f]s2c ' >/dev/null; do sleep 60; done   # fs2c (Studio, after fs2a) joins the candidates
C2="$W"
for n in fs2a fs2b fs2c fs2d; do
  for i in 200 400 600 800; do c=$(ck $n $i); [ -n "$c" ] && { fast $c "11 12"; C2="$C2 $c"; }; done
done
TOP=$(.venv/bin/python scripts/fast_pick.py --evals $EV --gen-prefix results/gen/fs_studio_ --base $BASE --cands $C2 --top 3 --stage rank)
log "phase 2 top 3: $TOP"
for c in $TOP; do bash $E gen $c; done
F=$(.venv/bin/python scripts/fast_pick.py --evals $EV --gen-prefix results/gen/fs_studio_ --base $BASE --cands $TOP --stage final --summary runs/fs1/pick2.json)
log "FINAL: $F"
bash $E sets $F
cp $F runs/fs1/final.pt
echo $F > runs/fs1/FINAL
log "ALL DONE"
