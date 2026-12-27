#!/bin/bash
cd "$(dirname "$0")/../.."
while [ ! -e runs/ct2a/ckpt_00300.pt ]; do sleep 30; done
while pgrep -f "train.py --name ct2a" > /dev/null; do sleep 20; done
cp -n runs/ct2a/ckpt_00300.pt runs/teachers/ct2a_00300.pt
bash runs/ct2b/cmd.sh > runs/ct2b/train.log 2>&1
P=.venv/bin/python
c=runs/ct2b/ckpt_00300.pt
$P -u scripts/elem_eval.py $c --sets everything2 ldl mgate movers hard --seeds 11 12 --out results/elements/eval_ct_studio.jsonl
$P -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/ct_studio_ct2b_300.json
$P -u scripts/student_crash_diag.py $c --set level > /dev/null
touch runs/ct2b/EVAL_DONE
