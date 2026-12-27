#!/bin/bash
# knob_eval.sh RUN: after RUN's after_se.sh (AFTER_DONE), the full student suite on RUN's best at fixed knob values s = 0, 0.5, 1
# (Studio, seeds 11/12), tags RUN-s000_bestN / RUN-s050_bestN / RUN-s100_bestN in results/student_el/full.jsonl; then runs/RUN/KNOB_DONE.
cd "$(dirname "$0")/.."
r=${1:?run}
until [ -e runs/$r/AFTER_DONE ]; do sleep 120; done
bit=$(.venv/bin/python -c "import torch;print(torch.load('runs/$r/best.pt',map_location='cpu',weights_only=False)['it'])")
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
for s in 0 0.5 1; do
  t=$(printf "%s-s%03d_best%d" $r $(echo "$s*100/1" | bc) $bit)
  echo "knob $s tag $t $(date)"
  $CAF .venv/bin/python -u scripts/student_el_eval.py runs/$r/best.pt --suite full --safety $s --tag $t > runs/$r/knob_$s.log 2>&1 || echo "FAILED $s"
done
touch runs/$r/KNOB_DONE; echo "KNOB_DONE $(date)"
