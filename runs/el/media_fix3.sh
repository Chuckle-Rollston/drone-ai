#!/bin/bash
# 25 Dec 04:10: after perf 9b6b3ca (drone drawn in the Metal renderer), the slow renders were stopped (el3a 800 had movers done; el2a
# 1000 had the everything2 success clip) and the rest is re-rendered fast on the M1 Pro (updated copy).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
bash runs/el/m1pro_media.sh runs/el3a/ckpt_00800.pt media/elements_el3a_800_20261225 runs/el1a/ckpt_01200.pt runs/el/report_el3.md _2 hgate2 ldl
bash runs/el/m1pro_media.sh runs/el2a/ckpt_01000.pt media/elements_el2a_1000_20261225 runs/el1a/ckpt_01200.pt runs/el/report_el2.md _2 everything2
