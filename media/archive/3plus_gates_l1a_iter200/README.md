# Courses with 3 and more gates

Archived copy of the first version of media/3plus_gates (18 Dec 2026, commit d87be64): pilot l1a at training iteration 200, before it finished. Kept for comparison; the current videos are in media/3plus_gates.

Checkpoint: `runs/l1a/best.pt` (iteration 200). Made by `scripts/make_long_media.py`, seed 12345.

- Easy is difficulty 0: no obstacles, small turns. Hard is difficulty 1: obstacles, sharp turns, wind, pushes and a randomised drone.
- Success means every gate in order and direction, then slowing down without a crash. Time is from the start to the last gate.
- Each success video is the median-time flight among the successes of 100 random courses, not the best one. The crash is the one of median length.
- The mp4 files play at 1/2 speed, the GIF at real speed. The last gate is blue, all others are orange.

| Video | Gates | Difficulty | This flight | Success rate of the setting |
|---|---|---|---|---|
| [03_gates_easy.mp4](03_gates_easy.mp4) | 3 | easy | success, 1.85 s | 100 of 100 (100%) |
| [03_gates_hard.mp4](03_gates_hard.mp4) | 3 | hard | success, 2.84 s | 34 of 100 (34%) |
| [06_gates_easy.mp4](06_gates_easy.mp4) | 6 | easy | success, 3.38 s | 100 of 100 (100%) |
| [06_gates_hard.mp4](06_gates_hard.mp4) | 6 | hard | success, 5.79 s | 6 of 100 (6%) |
| [06_gates_hard_crash.mp4](06_gates_hard_crash.mp4) | 6 | hard | crash (hit gate) after 1.67 s, 1 of 6 gates passed | 6 of 100 (6%) |
| [12_gates_easy.mp4](12_gates_easy.mp4) | 12 | easy | success, 6.48 s | 100 of 100 (100%) |
| [24_gates_easy.mp4](24_gates_easy.mp4) | 24 | easy | success, 16.75 s | 19 of 100 (19%) |
| [06_gates_hard.gif](06_gates_hard.gif) | 6 | hard | success, 5.79 s (same flight as the mp4) | 6 of 100 (6%) |

All settings tried. One without a success has no success video.

| Gates | Difficulty | Success | Gates passed on average | Average time of successes |
|---|---|---|---|---|
| 3 | easy | 100 of 100 (100%) | 3.0 | 1.85 s |
| 3 | hard | 34 of 100 (34%) | 1.5 | 2.81 s |
| 6 | easy | 100 of 100 (100%) | 6.0 | 3.38 s |
| 6 | hard | 6 of 100 (6%) | 1.6 | 5.76 s |
| 12 | easy | 100 of 100 (100%) | 12.0 | 6.48 s |
| 12 | hard | 0 of 100 (0%) | 1.2 | - |
| 24 | easy | 19 of 100 (19%) | 10.9 | 16.64 s |
| 24 | hard | 0 of 100 (0%) | 1.9 | - |
