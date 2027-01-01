#!/bin/bash
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
O=media/hgate_solved_hgt7e_400_20261225; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
until [ -f runs/el/MEDIA_HGT7E_DONE ] || ! pgrep -f media_hgt7e.sh >/dev/null; do sleep 30; done
[ -f runs/el/MEDIA_HGT7E_DONE ] || { echo "render failed"; exit 1; }
test -e $O/README.md && { echo "README exists"; exit 1; }
{ cat <<'MD'
# Horizontal gates solved: hgt7e 400 (25 Dec 2026)

`runs/hgt7e/ckpt_00400.pt` (branch elements-perf2) is the first teacher of the elements line that flies horizontal gates (climb or dive
through a flat gate) and still passes the full base rule against el2c 600. Its lineage: el2c 600, then hgt7 (a 500-iteration push with
horizontal gates on 90 % of courses, a waypoint through the gate, an alignment bonus and a braking ramp), then two consolidations
(hgt7c: old_share 0.6; hgt7e: old_share 0.7, lower lr).

Studio (MPS), seeds 11/12, two-seed means:

| | el2c 600 (previous base) | hgt7e 400 |
|---|---|---|
| horizontal gates, climbs passed once reached | 10.6 % | 72.6 % |
| horizontal gates, dives passed | 3.8 % | 2.1 % |
| old_hard | 87.9 % | 89.8 % |
| gen2 | 84.5 % | 83.0 % |
| everything2 / s per gate | 51.7 % / 0.761 | 56.1 % / 0.794 |
| loop-de-loop rate (G1 -> G5) | 87.7 % | 91.4 % |
| multi-loop power loops (hard set) | 94.7 % | 92.3 % |
| hairpins (hard set) | 89.2 % | 89.5 % |
| sliding gates (gate rate) | 87.5 % | 88.3 % |
| moving + bobbing obstacles | 71.1 % | 68.8 % |
| hard courses | 60.1 % | 57.4 % |

Dives are still unsolved: the set has only 25 diving gates, and a dive clip appears below only if one was passed by a fully
successful flight. The scripted pilot (dronerl/pilot.py HGatePilot) flies them 68-76 %.

## Clips

Real time plus a 0.5x copy of each success; off-screen render, seed 31. `README_hgate.md` and `README_elements.md` list each clip;
`*_el2c_600_same_course*.mp4` shows the previous base on the same course where it failed.

MD
grep "^- " $O/README_hgate.md; grep "^- " $O/README_elements.md; } > $O/README.md
mkdir -p $MAIN/$O && cp -n $O/* $MAIN/$O/ && echo "copied $(ls $O | wc -l) files"
