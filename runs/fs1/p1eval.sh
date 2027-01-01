#!/bin/bash
# p1eval.sh: part of the overnight driver (Studio): phase 1 waits -> one-machine evaluation -> pick -> phase 2 (Studio + M1 Max) -> evaluation -> final pick.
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

# ---------------- phase 1 evaluation (Studio)
while pgrep -f 'train.py --name [f]s1f ' >/dev/null; do sleep 60; done   # fs1f (fs1a 1200 pushed further, Studio) joins the candidates
CANDS=""
for n in fs1a fs1b fs1c fs1d fs1e fs1f; do
  L=$(latest $n); [ -z "$L" ] && continue
  for i in 300 600 900; do c=$(ck $n $i); [ -n "$c" ] && fast $c 11; done
  fast $L 11
  P=$(ls runs/$n/ckpt_*.pt | sort | tail -2 | head -1)
  for c in $P $L; do fast $c "11 12"; CANDS="$CANDS $c"; done
done
CANDS=$(echo $CANDS | tr ' ' '\n' | sort -u | tr '\n' ' ')
log "phase 1 candidates: $CANDS"
TOP=$(.venv/bin/python scripts/fast_pick.py --evals $EV --gen-prefix results/gen/fs_studio_ --base $BASE --cands $CANDS --top 3 --stage rank)
log "top 3 by s/gate within 5 points on the fast set: $TOP"
for c in $TOP; do bash $E gen $c; done
W=$(.venv/bin/python scripts/fast_pick.py --evals $EV --gen-prefix results/gen/fs_studio_ --base $BASE --cands $TOP --stage final --summary runs/fs1/pick1.json)
log "PHASE 1 WINNER: $W"
bash $E sets $BASE; bash $E sets $W
WN=$(echo $W | cut -d/ -f2)
ARM=$(grep "^$WN " runs/fs1/arms.txt | cut -d' ' -f2-)
[ "$W" = "$BASE" ] && ARM="r_gate_fast=20 gate_tau=1.0 r_time=0.02 priv_leg_time=1"
PUSH=$(echo "$ARM" | .venv/bin/python -c "
import sys
kv = dict(x.split('=') for x in sys.stdin.read().split())
for k, f in (('r_gate_fast', 1.5), ('k_fast', 1.5)):
    if k in kv: kv[k] = str(round(float(kv[k]) * f, 3))
if 'r_time' in kv: kv['r_time'] = str(round(float(kv['r_time']) + 0.01, 3))
print(' '.join(f'{k}={v}' for k, v in kv.items()))")
log "winner arm: $ARM; push arm: $PUSH"
echo "fs2a $ARM" >> runs/fs1/arms.txt; echo "fs2b $PUSH" >> runs/fs1/arms.txt
touch runs/fs1/PHASE1_DONE

echo "$W" > runs/fs1/W1
echo "$ARM" > runs/fs1/ARM1
echo "$PUSH" > runs/fs1/PUSH1
