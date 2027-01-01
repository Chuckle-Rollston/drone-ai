#!/bin/bash
# After sf3i's sweep (SWEPT): hgate_diag at s = 1, seeds 11 / 12 on the M1 Pro for sf3b 400, sf3i 400, sf3i 300 (climb-only course success,
# climbing-gate pass rate), same machine as the sweep -> results/elements/hgate_diag_m1pro.jsonl.
cd ~/drone-ai-remote/elements2
until [ -f runs/sf3i/SWEPT ]; do sleep 120; done
until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'sf3i hgate diag elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner
for c in runs/sf3i/ckpt_00300.pt runs/sf3i/ckpt_00200.pt; do for s in 11 12; do
  caffeinate -is .venv/bin/python -u scripts/hgate_diag.py $c --set hgate --seed $s --safety 1.0 --out results/elements/hgate_diag_m1pro.jsonl > /dev/null 2>&1
done; done
rm -rf ~/drone-ai-remote/.m1pro_lock; touch runs/sf3i/DIAG
