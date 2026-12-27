#!/bin/bash
# knob_eval_last.sh RUN: after RUN's KNOB_DONE, the fixed-knob full suites (s = 0, 0.5, 1) on RUN's last.pt too (tags RUN-sXXX_last600;
# skipped if already present, e.g. best = last), then runs/RUN/KNOB_LAST_DONE. s4k showed that best.pt (chosen with random s) can trail last.
cd "$(dirname "$0")/.."
r=${1:?run}
until [ -e runs/$r/KNOB_DONE ]; do sleep 120; done
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
for s in 0 0.5 1; do
  t=$(printf "%s-s%03d_last600" $r $(echo "$s*100/1" | bc))
  grep -q "\"tag\": \"$t\"" results/student_el/full.jsonl && continue
  echo "knob last $s tag $t $(date)"
  $CAF .venv/bin/python -u scripts/student_el_eval.py runs/$r/last.pt --suite full --safety $s --tag $t > runs/$r/knob_last_$s.log 2>&1 || echo "FAILED $s"
done
touch runs/$r/KNOB_LAST_DONE; echo "KNOB_LAST_DONE $(date)"
