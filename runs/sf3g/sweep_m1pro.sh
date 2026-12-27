#!/bin/bash
# sf3g sweep on the M1 Pro (27 Dec 2026: Studio GPU paused by the owner). Waits for sf3g's ckpt 400 and the end of its training (lock free),
# then under the lock sweeps sf3b 400, sf3g 300 and sf3g 400 on one machine (s = 0 / 1, seeds 11 / 12, the sf3 sets).
cd ~/drone-ai-remote/elements2
SETS="old_hard gen2 everything2 level hgate hgate2 ldl movers movers_hard mloop hairpin hard"
until [ -f runs/sf3g/ckpt_00400.pt ] && ! pgrep -f "name sf3g" > /dev/null; do sleep 120; done
until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; echo 'sf3g sweep elements2 agent' > ~/drone-ai-remote/.m1pro_lock/owner
for c in runs/teachers/sf3b_00400.pt runs/sf3g/ckpt_00400.pt runs/sf3g/ckpt_00300.pt; do
  caffeinate -is .venv/bin/python -u scripts/safety_sweep.py $c --s 0 1 --sets $SETS --seeds 11 12 --out results/safety/sweep_sf3g_m1pro.jsonl
done
rm -rf ~/drone-ai-remote/.m1pro_lock; touch runs/sf3g/SWEPT
