#!/bin/bash
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
O=media/hgc1d_500_20261225; MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
until [ -f runs/el/MEDIA_HGC1D_DONE ] || ! pgrep -f media_hgc1d.sh >/dev/null; do sleep 30; done
[ -f runs/el/MEDIA_HGC1D_DONE ] || { echo "render failed"; exit 1; }
test -e $O/README.md && { echo "README exists"; exit 1; }
{ cat <<'MD'
# hgc1d 500: the smooth base of the elements line (25 Dec 2026)

`runs/hgc1d/ckpt_00500.pt` (branch elements-perf2). It flies horizontal gates, passes the full base rule against el2c 600, and is
smoother than sp1e, the teacher every good camera student came from.
- Line: ct3b 300 (the student agent's calm, smooth teacher: speed rewards off, wider obstacle margin, k_smooth 0.4), then hgc1 (a
  500-iteration horizontal-gate push, imitating the scripted pilot HGatePilot's flights), then hgc1d (a 500-iteration consolidation,
  old_share 0.65, el2c element shares, imitation 0.02 falling to 0).
- Without the imitation the same push reached only 42 % of climbs (hgc2).

Studio (MPS), seeds 11/12, two-seed means:

| | el2c 600 | hgt7e 400 | **hgc1d 500** |
|---|---|---|---|
| horizontal gates: climbs / dives passed once reached | 10.6 / 3.8 % | 72.6 / 2.1 % | **81.9 / 1.9 %** |
| old_hard / gen2 | 87.9 / 84.5 | 89.8 / 83.0 | **94.5 / 87.0** |
| moving + bobbing obstacles / hard courses | 71.1 / 60.1 | 68.8 / 57.4 | **69.7 / 61.7** |
| multi-loop power loops / hairpins (hard set) | 94.7 / 89.2 | 92.3 / 89.5 | **97.5 / 92.3** |
| everything2 / s per gate | 51.7 / 0.761 | 56.1 / 0.794 | **61.0 / 0.837** |
| loop-de-loop rate / sliding-gate rate | 87.7 / 87.5 | 91.4 / 88.3 | **83.3 / 89.0** |
| roll / pitch chatter (level courses; sp1e 0.047 / 0.038) | 0.118 / 0.102 | 0.118 / 0.117 | **0.025 / 0.028** |

Costs: about 10 % slower per gate than el2c (a speed-recovery run, hgs1, is testing that), and dives are still unsolved (a dive push
with the pilot's dive flights follows).

## Clips

Real time plus a 0.5x copy of each success; off-screen render, seed 31. `*_el2c_600_same_course*.mp4` is the previous base on the same
course, where it failed.

MD
grep "^- " $O/README_hgate.md; grep "^- " $O/README_elements.md; } > $O/README.md
mkdir -p $MAIN/$O && cp -n $O/* $MAIN/$O/ && echo "copied $(ls $O | wc -l) files"
bash runs/el/reel3.sh
