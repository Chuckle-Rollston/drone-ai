#!/bin/bash
# bash runs/after_se.sh NAME TRAIN_PID
# While run NAME trains: every 100-iteration checkpoint gets the quick curve suite (seed 11) as soon as it appears.
# When TRAIN_PID exits: full suite (seeds 11/12) on best.pt (and on last.pt), then the comparison table vs p1_regular
# -> runs/NAME/compare.md, and runs/NAME/AFTER_DONE. A STOPPED file in runs/NAME skips the full suite.
cd "$(dirname "$0")/.."
name=$1; pid=$2
P=.venv/bin/python
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
log=runs/$name/after.log
done_list=runs/$name/curve_done.txt; touch $done_list
curve() {
  for c in runs/$name/ckpt_*.pt; do
    [ -e "$c" ] || continue
    grep -qx "$c" $done_list && continue
    it=$(basename $c .pt | sed 's/ckpt_0*//')
    echo "curve $c $(date)" >> $log
    $CAF $P -u scripts/student_el_eval.py $c --suite curve --tag "${name}_$it" --out-dir results/student_el >> $log 2>&1 && echo "$c" >> $done_list
  done
}
while kill -0 $pid 2>/dev/null; do curve; sleep 300; done
sleep 30; curve
if [ -e runs/$name/STOPPED ]; then echo "STOPPED marker: no full suite" >> $log; touch runs/$name/AFTER_DONE; exit 0; fi
bit=$($P -c "import torch;print(torch.load('runs/$name/best.pt',map_location='cpu',weights_only=False)['it'])")
echo "full best (it $bit) $(date)" >> $log
$CAF $P -u scripts/student_el_eval.py runs/$name/best.pt --suite full --tag "${name}_best$bit" --out-dir results/student_el >> $log 2>&1
lit=$($P -c "import torch;print(torch.load('runs/$name/last.pt',map_location='cpu',weights_only=False)['it'])")
if [ "$lit" != "$bit" ]; then
  echo "full last (it $lit) $(date)" >> $log
  $CAF $P -u scripts/student_el_eval.py runs/$name/last.pt --suite full --tag "${name}_last$lit" --out-dir results/student_el >> $log 2>&1
fi
{ echo "# $name vs p1_regular (Studio)"; echo; echo "## full suite, seeds 11/12"; echo
  $P scripts/student_el_table.py results/student_el/full.jsonl --machine CharlesacStudio
  echo; echo "## curve (seed 11)"; echo
  $P scripts/student_el_table.py results/student_el/curve.jsonl --machine CharlesacStudio; } > runs/$name/compare.md
echo "AFTER DONE $(date)" >> $log
touch runs/$name/AFTER_DONE
