#!/bin/bash
# DodgePilot feasibility on the M1 Pro (lock): movers_hard and movers, 256 courses, difficulty 0, seed 11; dodge at v_max 10 / 14, base HGatePilot 14.
cd ~/drone-ai-remote/elements2
until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'dodge feasibility elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner
for s in movers_hard movers; do
  for v in 10 14; do caffeinate -is .venv/bin/python -u scripts/movers_oracle_eval.py --set $s --n 256 --difficulty 0 --modes dodge --v-max $v --out results/elements/movers_oracle_dodge.jsonl; done
  caffeinate -is .venv/bin/python -u scripts/movers_oracle_eval.py --set $s --n 256 --difficulty 0 --modes base --v-max 14 --out results/elements/movers_oracle_dodge.jsonl
done
rm -rf ~/drone-ai-remote/.m1pro_lock; touch results/elements/dodge_feas.done
