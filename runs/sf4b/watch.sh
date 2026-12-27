#!/bin/bash
# sf4b checks (M1 Max): mgate_hard (whole set, seeds 11 + 12) at s = 0.5 and 1 on ckpt 300 / 600 / 900 / 1200 as they appear
# -> runs/sf4b/check.jsonl. Stop rule (coordinator): if the better of s = 0.5 / 1 (2-seed mean) is under 16 % at ckpt 600, stop the run
# (runs/sf4b/STOPPED). Then the full sweep on the checkpoint with the best mgate_hard (mean of s = 0.5 and 1) -> runs/sf4b/sweep.jsonl.
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -u"; SW="caffeinate -is $PY scripts/safety_sweep.py"; R=runs/sf4b
done_it=""
running() { pgrep -f "train.py --name sf4b " >/dev/null; }
score() {   # best-of-(s=0.5, s=1) and mean-of-both 2-seed mgate_hard success for a checkpoint
  $PY - "$1" <<"PYEOF"
import json, sys, collections
c = sys.argv[1]; v = collections.defaultdict(list)
for l in open("runs/sf4b/check.jsonl"):
    r = json.loads(l)
    if r["checkpoint"] == c and r["set"] == "mgate_hard": v[r["s"]].append(r["success_rate"])
m = {s: sum(x) / len(x) for s, x in v.items()}
print(f"{100 * max(m.values()):.2f} {100 * sum(m.values()) / len(m):.2f}")
PYEOF
}
while true; do
  for it in 00300 00600 00900 01200; do
    c=$R/ckpt_$it.pt
    if [ -f $c ] && [[ " $done_it " != *" $it "* ]]; then
      sleep 20
      $SW $c --s 0.5 1 --sets mgate_hard --seeds 11 12 --out $R/check.jsonl >> $R/check.log 2>&1
      done_it="$done_it $it"
      read best mean <<< "$(score $c)"; echo "$(date +%H:%M) ckpt $it mgate_hard best $best mean $mean" >> $R/check.log
      if [ $it = 00600 ] && awk "BEGIN{exit !($best < 16)}"; then
        echo "stopped at ckpt 600: mgate_hard best of s=0.5/1 $best % < 16 (stop rule)" > $R/STOPPED
        pkill -f "train.py --name sf4b "; sleep 10
      fi
    fi
  done
  running || break
  sleep 60
done
# best checkpoint by mean mgate_hard, then the full sweep (sf1c rows: runs/sf1c/sweep.jsonl and runs/sf4a/sweep.jsonl)
best_c=""; best_m=-1
for it in $done_it; do c=$R/ckpt_$it.pt; read b m <<< "$(score $c)"; if awk "BEGIN{exit !($m > $best_m)}"; then best_m=$m; best_c=$c; fi; done
echo "full sweep on $best_c (mgate_hard mean $best_m)" >> $R/check.log
O="--out $R/sweep.jsonl"; L=$R/sweep.log
$SW $best_c --s 0 0.5 1 --sets old_hard everything2 level --seeds 11 12 --episodes 512 $O > $L 2>&1
$SW $best_c --s 0 1 --sets mgate gen2 hard hairpin mloop ldl hgate movers --seeds 11 --episodes 512 $O >> $L 2>&1
$SW $best_c --s 0 --sets mgate_hard --seeds 11 12 $O >> $L 2>&1
echo "$best_c" > $R/SWEEP_DONE
