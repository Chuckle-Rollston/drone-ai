#!/bin/bash
# After s4k's after_se.sh (AFTER_DONE): full student suite on s4k's best at fixed knob values s = 0, 0.5, 1 (Studio, seeds 11/12),
# tags s4k-s000_bestN / s4k-s050_bestN / s4k-s100_bestN in results/student_el/full.jsonl (pick_student.py s4k-s050 etc. scores them).
cd "$(dirname "$0")/.."
until [ -e runs/s4k/AFTER_DONE ]; do sleep 120; done
bit=$(.venv/bin/python -c "import torch;print(torch.load('runs/s4k/best.pt',map_location='cpu',weights_only=False)['it'])")
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
for s in 0 0.5 1; do
  t=$(printf "s4k-s%03d_best%d" $(echo "$s*100/1" | bc) $bit)
  echo "knob $s tag $t $(date)"
  $CAF .venv/bin/python -u scripts/student_el_eval.py runs/s4k/best.pt --suite full --safety $s --tag $t > runs/s4k/knob_$s.log 2>&1 || echo "FAILED $s"
done
touch runs/s4k/KNOB_DONE; echo "KNOB_DONE $(date)"
