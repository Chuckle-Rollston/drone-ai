#!/bin/bash
# ct3a and ct3b side by side, then their evaluations (elements sets, gen_suite, smoothness, level crash/speed diag)
cd "$(dirname "$0")/.."
bash runs/ct3a/cmd.sh > runs/ct3a/train.log 2>&1 &
sleep 60
bash runs/ct3b/cmd.sh > runs/ct3b/train.log 2>&1
wait
P=.venv/bin/python
for r in ct3a ct3b; do
  c=runs/$r/ckpt_00300.pt
  $P -u scripts/action_smoothness.py $c
  $P -u scripts/elem_eval.py $c --sets everything2 ldl mgate movers hard --seeds 11 12 --out results/elements/eval_ct_studio.jsonl
  $P -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/ct_studio_${r}_300.json
  touch runs/$r/EVAL_DONE
done
