# Where s4x last600 fails on horizontal gates (hgate2, s = 1, seed 11, Studio, 28 Dec 2026)

`scripts/hgate_diag.py`; teacher sf3h 400 on the same courses for reference. "Reached" = the gate before the flat gate was passed.
In view = gate centre / any of centre + 4 corners inside the 96 px camera image (100 deg, 45 deg uptilt), no occlusion test.

| | s4x (student) | sf3h (teacher) |
|---|---|---|
| course success | 2.3 % | 67.4 % |
| climbing flat gates reached / pass rate | 413 / 40.4 % | 643 / 94.2 % |
| diving flat gates reached / pass rate | 17 / 0 % | 65 / 3.1 % |
| climbing: gate in view on the approach, passed (centre / any) | 96.5 / 99.7 % | 93.9 / 97.8 % |
| climbing: gate in view on the approach, failed (centre / any) | 95.4 / 97.9 % | 90.4 / 92.7 % |
| ... last 0.5 s, failed (centre / any) | 92.0 / 97.1 % | 83.7 / 87.9 % |
| failed approaches with the gate never in view | 0 | 0 |
| climbing failures | 246 | 37 |
| ... at the gate (ended < 1.5 m from its centre) | 135: HIT_GATE 130, MISSED 5 | 3: HIT_GATE 3 |
| ... before it (obstacles etc.) | 111: cylinder 67, box 17, missed 13, ground 12, gate 2 | 34: cylinder 23, box 7, ground 3 |
| at-gate failures: height vs gate plane, speed | 0.18 m below, 10.3 m/s | 0.13 m below, 8.7 m/s |

Reading: the flat gate is in the camera's view on ~97 % of approach frames whether the student passes or fails, as often as for the
teacher. Half the failures are the student clipping the frame of the flat gate from just below while pulling up into it, ~18 % faster
than the teacher. That points to a control/precision problem at the pull-up (where exactly to start the quarter-turn), not to the gate
being out of sight. The rest are obstacle hits on the approach, which the teacher also has at a lower rate. Caveat: "in view" is
geometric; a flat gate seen from below is foreshortened, so the opening may be only a few px wide in the 96 px image at the moment
it matters (depth/timing could still be a perception limit).
