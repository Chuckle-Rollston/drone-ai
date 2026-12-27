#!/bin/bash
cd "$(dirname "$0")/../.."
while kill -0 4697 2>/dev/null; do sleep 30; done
bash runs/ct2a/cmd.sh > runs/ct2a/train.log 2>&1
P=.venv/bin/python
c=runs/ct2a/ckpt_00300.pt
$P -u scripts/elem_eval.py $c --sets everything2 ldl mgate movers hard --seeds 11 12 --out results/elements/eval_ct_studio.jsonl
$P -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/ct_studio_ct2a_300.json
$P -u scripts/student_crash_diag.py runs/start/p1_regular_last.pt --teacher $c --set level > /dev/null
touch runs/ct2a/EVAL_DONE
