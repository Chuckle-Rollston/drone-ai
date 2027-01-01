# Safety-knob models (added 28 Dec 2026)

New "drone brains" from the 24–28 Dec work. Every one reads a **safety knob** `s` in [0, 1], fixed for the whole flight:
**0 = race (fastest, takes more risk)**, **1 = safest**. At s = 0.5 they fly like the pre-knob reward. The
success rule (all gates, then ≥0.5 s later below 3 m/s and above 0.5 m) is unchanged.

The older checkpoints in this folder (`teacher.pt`, `student.pt`, ...) are unchanged and have no knob.

| File | Kind | From run | md5 |
|---|---|---|---|
| `student_knob_s5b.pt` | **camera student (best)**, CountStudent: 96 px camera + IMU + knob | s5b last600 | a957b74ff94bdddf92ffb4e5737630ee |
| `student_knob_s4x.pt` | previous best camera student | s4x last600 | 1f2d9b00150551dcbb8ad12134c83b89 |
| `teacher_knob_sf3b.pt` | **teacher (main)**, privileged state + knob | sf3b ckpt 400 | e5b6fbc140f1cd081c9a74993a684c9e |
| `teacher_knob_sf3h.pt` | teacher, sf3b fine-tuned on climbing horizontal gates | sf3h ckpt 400 | ccf3eb7f9f95387e5a0b62f8a4eb8885 |
| `teacher_knob_sf1c.pt` | teacher, first knob teacher (from hgd4c) | sf1c ckpt 600 | 6d37564dfaa1b71747cc6177b82ab910 |
| `teacher_knob_sf4c.pt` | teacher, best on sliding (moving) gates | sf4c ckpt 600 | 393f3226874baf2a8a2c91725ffa46c7 |

Lineage: hgd4c → sf1c → sf3b → sf3h (teachers); sf1c → sf4c. Student: … s4k → s4o → s4t → s4u → s4x → s5b, distilled
by DAgger from sf1c, then sf3b, then sf3h (s4x, s5b).

## Code needed

- Teachers: any branch with the safety knob in `dronerl/env.py` (`elements-code` or `student-code`).
- Student: `student-code` (CountStudent, `--knob` vector input in `dronerl/student.py`).

## How to fly them at a chosen s

```
# teacher, in Python
from dronerl.policies import teacher_policy
pol = teacher_policy("checkpoints/teacher_knob_sf3b.pt", device, safety=0.0)   # 0 race ... 1 safe

# teacher, sweep over s on the element test sets (elements-code)
.venv/bin/python scripts/safety_sweep.py ...        # see the script's --help

# student, evaluation at fixed s (student-code)
.venv/bin/python scripts/student_el_eval.py checkpoints/student_knob_s5b.pt --suite full --seeds 11 12 --safety 1.0

# student video at fixed s
.venv/bin/python scripts/student_media.py checkpoints/student_knob_s5b.pt --safety 0.0 ...
```

Without `--safety`, the knob is drawn uniformly from [0, 1] per episode (as in training).

## Results (Studio unless noted, seeds 11/12, success %)

**Teachers at s = 1** (s = 0 is 7–10% faster per gate):

| set | sf1c | sf3b | sf3h (M1 Pro) | sf4c |
|---|---|---|---|---|
| old_hard (two-gate) | – | 97.0 | 97.8 | 96.5 |
| everything2 (all elements) | – | 69.6 | 70.4 | 71.6 |
| loop-de-loop | – | 82.3 | 82.6 | – |
| multi-loop | – | 84.9 | 84.0 | – |
| hairpin (180°) | – | 78.2 | 76.0 | – |
| moving obstacles | – | 76.9 | 74.6 | – |
| sliding gates (mgate_hard) | 11.2 | – | – | 23.2 |
| horizontal gates, climb-only courses | – | 57.4 | 65.1 | – |
| hgate2 | – | 61.7 | 67.0 | – |

Chatter (roll/pitch action change) ≤ 0.023 for all. Diving horizontal gates are not solved by any teacher (<1%).

**Student s5b at s = 1:** pick score 0.6620 (s4x 0.6495; sf3b-taught control s5c 0.6562; a second sf3h seed, s5e, 0.6624).
Two-gate 47.8%, long 19.2%, split-S 17.1%, hgate2 4.1%.

**Student s4x at s = 1:** pick score 0.6495 (previous best s4u 0.6398). Two-gate ~48%, long courses 19.5%,
split-S 15.8%, hgate2 2.9% (fails by clipping flat gates from below: a control limit, not perception; see
`results/student_el/hgate_diag_s4x.md`). Knob sweep: speed falls smoothly from s = 0 to 1 (two-gate lap ≈1.54 → 1.62 s).

Full tables: `results/student_el/knob_s5bcd_last600.md`, `results/student_el/knob_s4xy_last600.md`, `results/student_el/switch_cost_s4x_hg.md`,
`results/safety/*.jsonl`, and the LOG.md diaries on each branch.

Not on hardware yet. Videos (not in git): `media/student_el_s4x_20261228/`, `media/hgate_climb_sf3h_400_20261228/`,
`media/safety_knob_*_20261227/`, `media/daily_reel/reel_20261228.mp4`.
