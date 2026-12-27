#!/bin/bash
# hgate2 (seed 11) for START_CK (tag START_TAG) and every checkpoint of RUNs once each has AFTER_DONE -> results/student_el_hg (switch_cost --hg).
# bash runs/hg_curve.sh START_CK START_TAG RUN [RUN ...]; touches runs/<first RUN>/HG_DONE at the end.
cd "$(dirname "$0")/.."
P=.venv/bin/python; sck=$1; stag=$2; shift 2
grep -q "\"tag\": \"$stag\"" results/student_el_hg/full.jsonl 2>/dev/null || \
  $P -u scripts/student_el_eval.py $sck --suite full --only hgate2 --seeds 11 --tag $stag --out-dir results/student_el_hg
for r in "$@"; do
  until [ -f runs/$r/AFTER_DONE ]; do sleep 300; done
  for i in 100 200 300 400 500 600; do
    ck=runs/$r/ckpt_00$i.pt; [ $i = 600 ] && [ ! -f $ck ] && ck=runs/$r/last.pt
    $P -u scripts/student_el_eval.py $ck --suite full --only hgate2 --seeds 11 --tag ${r}_$i --out-dir results/student_el_hg
  done
done
touch runs/$1/HG_DONE
