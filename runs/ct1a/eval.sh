#!/bin/bash
# ct1a teacher evaluation (Studio, seeds 11/12), same scripts as elements2's drivers; el2c 600's Studio numbers are in elements2's
# results/elements/eval_studio_v2.jsonl and results/gen/el_studio_*.json
cd "$(dirname "$0")/../.."
while kill -0 97686 2>/dev/null; do sleep 30; done
P=.venv/bin/python
for c in runs/ct1a/ckpt_00400.pt; do
  $P -u scripts/elem_eval.py $c --sets everything2 ldl mgate movers hard --seeds 11 12 --out results/elements/eval_ct_studio.jsonl
  $P -u scripts/gen_suite.py $c --only old_hard,gen2 --out results/gen/ct_studio_ct1a_400.json
done
touch runs/ct1a/EVAL_DONE
