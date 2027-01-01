#!/bin/bash
# Self-imitation statistics + demos on the M1 Pro (lock), after the DodgePilot feasibility job: sf3b 400, 512 fresh layouts (movers /
# movers_hard alternating, seeds 4100+), 16 noisy tries each at s = 1 / 0.5, keep 2 successes per failing layout -> runs/self_demos/m1.
cd ~/drone-ai-remote/elements2
until [ -f results/elements/dodge_feas.done ]; do sleep 60; done
until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'self demos elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner
caffeinate -is .venv/bin/python -u scripts/record_self_demos.py runs/teachers/sf3b_00400.pt --out runs/self_demos/m1 --layouts 512 --batch 64 --tries 16
rm -rf ~/drone-ai-remote/.m1pro_lock; touch runs/self_demos/m1/DONE
