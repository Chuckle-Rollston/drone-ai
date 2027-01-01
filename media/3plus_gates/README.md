# Courses with 3 and more gates

Checkpoint: `checkpoints/teacher_long.pt` (iteration 2500). Made by `scripts/make_long_media.py`, seed 12345.

- Easy is difficulty 0: no obstacles, small turns. Hard is difficulty 1: obstacles, sharp turns, wind, pushes and a randomised drone.
- Success means every gate in order and direction, then slowing down without a crash. Time is from the start to the last gate.
- Each success video is the median-time flight among the successes of 100 random courses, not the best one. The crash is the one of median length.
- The mp4 files play at 1/2 speed, the GIF at real speed. The last gate is blue, all others are orange.

| Video | Gates | Difficulty | This flight | Success rate of the setting |
|---|---|---|---|---|
| [03_gates_easy.mp4](03_gates_easy.mp4) | 3 | easy | success, 1.82 s | 100 of 100 (100%) |
| [03_gates_hard.mp4](03_gates_hard.mp4) | 3 | hard | success, 2.53 s | 98 of 100 (98%) |
| [06_gates_easy.mp4](06_gates_easy.mp4) | 6 | easy | success, 3.32 s | 100 of 100 (100%) |
| [06_gates_hard.mp4](06_gates_hard.mp4) | 6 | hard | success, 5.25 s | 91 of 100 (91%) |
| [06_gates_hard_crash.mp4](06_gates_hard_crash.mp4) | 6 | hard | crash (hit gate) after 3.61 s, 4 of 6 gates passed | 91 of 100 (91%) |
| [12_gates_easy.mp4](12_gates_easy.mp4) | 12 | easy | success, 6.36 s | 100 of 100 (100%) |
| [12_gates_hard.mp4](12_gates_hard.mp4) | 12 | hard | success, 10.76 s | 82 of 100 (82%) |
| [24_gates_easy.mp4](24_gates_easy.mp4) | 24 | easy | success, 17.09 s | 52 of 100 (52%) |
| [24_gates_hard.mp4](24_gates_hard.mp4) | 24 | hard | success, 21.82 s | 59 of 100 (59%) |
| [06_gates_hard.gif](06_gates_hard.gif) | 6 | hard | success, 5.25 s (same flight as the mp4) | 91 of 100 (91%) |

All settings tried. One without a success has no success video.

| Gates | Difficulty | Success | Gates passed on average | Average time of successes |
|---|---|---|---|---|
| 3 | easy | 100 of 100 (100%) | 3.0 | 1.82 s |
| 3 | hard | 98 of 100 (98%) | 3.0 | 2.52 s |
| 6 | easy | 100 of 100 (100%) | 6.0 | 3.32 s |
| 6 | hard | 91 of 100 (91%) | 5.8 | 5.28 s |
| 12 | easy | 100 of 100 (100%) | 12.0 | 6.36 s |
| 12 | hard | 82 of 100 (82%) | 10.9 | 10.79 s |
| 24 | easy | 52 of 100 (52%) | 16.6 | 16.94 s |
| 24 | hard | 59 of 100 (59%) | 19.0 | 21.98 s |
