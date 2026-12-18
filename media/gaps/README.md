# Flying through gaps between poles: before and after

The complaint: `checkpoints/teacher_long.pt` flies AROUND a pair of poles instead of through the gap between them
(for example `media/3plus_gates/24_gates_hard.mp4`). Several fix attempts were trained in worktree `agent-a59baf81121dc9d1a`: l1e and l1f (cross-track reward to the obstacle-aware
shortest route plus mid-course starts; both stopped at 0% through), l1g (the same plus the route given to the policy as an
input, `route_obs=6`; stopped at ~235), l1h (route as input and obstacles hidden from the policy, `obst_obs=0`: it only
follows the planner's route; stopped at ~370), and l1j (route input with obstacles visible, a 0.5 m route margin and a
behaviour-cloning term toward a scripted route-following pilot). l1i (a variant of l1h) was not filmed: its training evals
matched l1h (2 m gap test: 98-100% through, 5-10% success). This folder shows their checkpoints next to teacher_long on the same courses. Made with scratch scripts using that worktree's `dronerl/gaps.py` classifier and `dronerl/video.py`.

- "Through" means the flown path crosses the line between the two pole centres between the poles (classifier `dronerl.gaps.classify`
  on the test courses, `scripts/gap_usage.py` logic on random courses). Clips labelled `through` were checked frame by frame.
- Each gap clip is the median-lap success on course variant 0 among the successes whose number of threaded pairs is the median one,
  so it is typical, not the best. Videos play at half speed; the GIF at real speed.
- Run l1e (iteration 100) was checked too and stopped: 0.0% through on the 2 m test (training eval). No l1e videos were made.
- Machines: everything in `teacher_long_before/`, `teacher_long_lined_up_ILLUSTRATION/` and `l1f_it100/` was evaluated and rendered
  on the M4 Max (training machine); `l1f_it200/` and all `l1g_*`, `l1h_*` and `l1j_*` folders on the M1 Pro (`charless-MacBook-Pro.local`; code
  at d664825 for l1f/l1g, 27aaf83 for l1h (adds `obst_obs`), 501df98 for l1j). The two give the same numbers to within noise, not bit-for-bit (teacher_long is in the table for both).
- In short: teacher_long, l1f and l1g go around (0-1.5% through). l1h really flies through the gaps (the top views show it), but
  nearly every flight then hits a pole, so its "through" clips are rare successes, labelled with how rare. See the typical-crash clips.

## Through-rates

Share of pole pairs flown between the poles ("through"), with the success rate in brackets. Gap test courses: 256 flights per
width over 8 fixed 6-gate courses (5 pole pairs each, on the straight line of every leg after the first), difficulty 1, seed 21,
normal start. Random 24-gate hard courses: the 100 flights of seed 12345 (the setting of media/3plus_gates/24_gates_hard.mp4),
counting every pair of obstacles on opposite sides of a leg's straight line (most are wider than 2 m). "Through" is a share of the pairs actually reached: a run that crashes early reaches few pairs, so always read it together with the success rate.

| Checkpoint | 1.2 m gaps | 1.5 m | 2 m | 3 m | 24 gates, hard |
|---|---|---|---|---|---|
| teacher_long (before), M1 Pro | 0.0% (96.1%) | 0.0% (97.3%) | 0.0% (98.0%) | 0.0% (96.5%) | 0.3% of 1357 (61.0%) |
| teacher_long (before), M4 Max | 0.0% (96.1%) | 0.0% (97.3%) | 0.0% (98.0%) | 0.0% (96.5%) | 0.3% of 1352 (59.0%) |
| l1f iteration 100 (stopped run), M4 Max | 0.0% (97.3%) | 0.0% (98.0%) | 0.0% (96.1%) | 0.0% (93.0%) | 0.6% of 1079 (42.0%) |
| l1f iteration 200 (stopped run), M1 Pro | 0.0% (92.2%) | 0.0% (89.8%) | 0.0% (85.5%) | 0.1% (66.4%) | 0.8% of 951 (33.0%) |
| l1g iteration 100 (stopped run), M1 Pro | 0.0% (83.2%) | 0.0% (80.9%) | 0.0% (79.7%) | 0.1% (71.1%) | 1.0% of 786 (13.0%) |
| l1g iteration 200 (stopped run), M1 Pro | 0.0% (77.7%) | 0.2% (76.2%) | 0.6% (71.1%) | 1.5% (63.3%) | 1.0% of 732 (15.0%) |
| l1h iteration 100 (stopped run), M1 Pro | 71.9% (0.8%) | 83.9% (0.8%) | 96.4% (1.6%) | 97.8% (37.9%) | 22.3% of 233 (0.0%) |
| l1h iteration 200 (stopped run), M1 Pro | 49.6% (2.3%) | 60.0% (1.6%) | 77.7% (2.7%) | 94.4% (14.8%) | 20.4% of 269 (0.0%) |
| l1h iteration 300 (stopped run), M1 Pro | 51.8% (2.3%) | 61.7% (3.1%) | 79.8% (3.5%) | 94.4% (16.4%) | 14.6% of 260 (0.0%) |
| l1j iteration 100, M1 Pro | 0.2% (85.5%) | 0.2% (85.9%) | 1.0% (83.6%) | 1.9% (69.5%) | 6.2% of 471 (1.0%) |

## Files

### teacher_long_before/

teacher_long.pt, the policy before the fix, normal start.

- [frames_checked_24gates_ep89.png](teacher_long_before/frames_checked_24gates_ep89.png): video frames at 15.3 s and 15.65 s of the ep89 clip.
- [frames_checked_gap2m.png](teacher_long_before/frames_checked_gap2m.png): frames of the 2 m clip at two pairs (0.98 s and 1.80 s flight time); the top-view inset shows the path outside the pair.
- [teacher_long_24gates_ep89_leg10_topzoom.png](teacher_long_before/teacher_long_24gates_ep89_leg10_topzoom.png): top-view zoom of that leg (white lines join the pairs it passed between).
- [teacher_long_24gates_hard_seed12345_ep17.mp4](teacher_long_before/teacher_long_24gates_hard_seed12345_ep17.mp4): 24 gates hard, seed 12345, episode 17: the same flight as media/3plus_gates/24_gates_hard.mp4 (median-time success, 21.82 s). 0 of 10 flanking pairs threaded.
- [teacher_long_24gates_hard_seed12345_ep89_most_threading.mp4](teacher_long_before/teacher_long_24gates_hard_seed12345_ep89_most_threading.mp4): same 100 courses, the success with the most threading: 2 of 14 pairs, both on the leg into gate 10, where it passes between a box and two thin poles 3.5-4.1 m apart (around 15.5 s in the video). The rest it flies around.
- [teacher_long_gap1.2m_around.mp4](teacher_long_before/teacher_long_gap1.2m_around.mp4): 1.2 m gaps, 0 of 5 pairs threaded (all 256 flights: 0.0% through).
- [teacher_long_gap1.5m_around.mp4](teacher_long_before/teacher_long_gap1.5m_around.mp4): 1.5 m gaps, 0 of 5 threaded (0.0%).
- [teacher_long_gap2m_around.gif](teacher_long_before/teacher_long_gap2m_around.gif): same flight as the 2 m mp4, real speed.
- [teacher_long_gap2m_around.mp4](teacher_long_before/teacher_long_gap2m_around.mp4): 2 m gaps, 0 of 5 threaded (0.0%).
- [teacher_long_gap3m_around.mp4](teacher_long_before/teacher_long_gap3m_around.mp4): 3 m gaps, 0 of 5 threaded (0.0%).

### teacher_long_lined_up_ILLUSTRATION/

**Illustration only, not a learned result.** teacher_long started in flight at 12 m/s, already lined up on the
straight line of a leg 20% of the way along it (not from the normal start). Started like this it threads the pair right in front
of it in 128 of 128 flights (also 128 of 128 when started 5% along), then goes around every later pair (0 of 261-273). Started right
at the previous gate's plane it threads only 6%. So the policy can fly through a 2 m gap; the choice to go around is made
before the gate that comes before the pair.

- [frames_checked.png](teacher_long_lined_up_ILLUSTRATION/frames_checked.png): frames at 0.10, 0.23 and 0.95 s: between the red and purple poles of the first pair, then outside the green pole of the next.
- [teacher_long_gap2m_started_lined_up_ILLUSTRATION.mp4](teacher_long_lined_up_ILLUSTRATION/teacher_long_gap2m_started_lined_up_ILLUSTRATION.mp4): ILLUSTRATION ONLY. teacher_long dropped in at 12 m/s, lined up 20% of the way along the leg to gate 2, on the 2 m course: goes straight between the red and purple poles of the first pair (0.23 s), then round the outside of every later pair. Not a trained result.
- [topview_normal_vs_lined_up_start.png](teacher_long_lined_up_ILLUSTRATION/topview_normal_vs_lined_up_start.png): top view: red = normal start (around every pair), yellow = lined-up start (through the first pair, around the rest).

### l1f_it100/

l1f iteration 100 (stopped run; `runs/l1f/last.pt` copied at 13:21). 0.0% through at every width; only the 2 m clip was made. M4 Max.

- [l1f_it100_gap2m_around.mp4](l1f_it100/l1f_it100_gap2m_around.mp4): 2 m gaps, normal start: 0 of 5 threaded, lap 4.52 s average. Same course as teacher_long_gap2m_around.mp4.
- [topview_gap2m_teacher_long_vs_l1f_it100.png](l1f_it100/topview_gap2m_teacher_long_vs_l1f_it100.png): top view, same 2 m course: red teacher_long, green l1f it100. The detours are a little tighter, still around every pair.

### l1f_it200/

l1f iteration 200 (stopped run at ~205; copied 13:40). Still 0.0% through; crashes into poles rising (11% on 2 m, 28% on 3 m). Only the 2 m clip. M1 Pro.

- [l1f_it200_gap2m_around.mp4](l1f_it200/l1f_it200_gap2m_around.mp4): 2 m gaps, normal start: 0 of 5 threaded. Same course as teacher_long_gap2m_around.mp4.
- [topview_gap2m_teacher_long_vs_l1f_it200.png](l1f_it200/topview_gap2m_teacher_long_vs_l1f_it200.png): top view, same 2 m course: red teacher_long, green l1f it200. Slightly tighter detours, still around every pair.

### l1g_it100/

l1g iteration 100 (route as an input; `runs/l1g/last.pt` copied 13:55). 0.0% through on 1.2-2 m, 1 pair of 1091 on 3 m; more crashes than teacher_long (success 80% on 2 m, 13% on 24 gates). Only the 2 m clip. M1 Pro.

- [l1g_it100_gap2m_around.mp4](l1g_it100/l1g_it100_gap2m_around.mp4): 2 m gaps, normal start: 0 of 5 threaded. Same course as teacher_long_gap2m_around.mp4.
- [topview_gap2m_teacher_long_vs_l1g_it100.png](l1g_it100/topview_gap2m_teacher_long_vs_l1g_it100.png): top view, same 2 m course: red teacher_long, green l1g it100.

### l1g_it200/

l1g iteration 200 (copied 14:10; the run was stopped at ~235, so this is its last checkpoint). First threading, but rare: 0.0% / 0.2% / 0.6% / 1.5% through on 1.2 / 1.5 / 2 / 3 m gaps, while crashes into poles rose (22% of flights on 2 m, 30% on 3 m). M1 Pro.

- [frames_checked_through.png](l1g_it200/frames_checked_through.png): frames of the best-case clip at 3.10 s and 3.25 s flight time: approaching, then between the yellow (left) and green (right) poles.
- [l1g_it200_gap2m_around.mp4](l1g_it200/l1g_it200_gap2m_around.mp4): 2 m gaps, typical flight (the median success threads 0 of 5): around every pair.
- [l1g_it200_gap2m_through1of5_bestcase.mp4](l1g_it200/l1g_it200_gap2m_through1of5_bestcase.mp4): best case, not typical (3 of 186 successes on this course thread one pair): threads the pair after gate 4 at 3.25 s flight time (6.5 s in the video), between the yellow and green poles at 24 m/s; around the other four.
- [topview_gap2m_teacher_long_vs_l1g_it200.png](l1g_it200/topview_gap2m_teacher_long_vs_l1g_it200.png): top view, same 2 m course: red teacher_long, green l1g it200 typical flight.

### l1h_it100/

l1h iteration 100 (route as input, obstacles hidden; copied 14:20). **It flies through the gaps, but it crashes almost every time**: of the pairs it reaches it threads 72-98%, yet success is only 1-2% on 1.2-2 m gaps and 38% on 3 m, nearly all crashes into poles (97% of flights on 2 m), and 0 of 100 on 24-gate courses. The threading clips are real but they are among the rare successes. M1 Pro.

- [frames_checked_crash_2m.png](l1h_it100/frames_checked_crash_2m.png): frames of the crash clip at 1.05 s (into the first gap) and 1.55 s (hitting the yellow pole).
- [frames_checked_through_2m.png](l1h_it100/frames_checked_through_2m.png): frames of the 2 m through clip at 1.10, 1.75 and 2.85 s: between red/purple, yellow/green and yellow/green poles.
- [l1h_it100_gap2m_through.gif](l1h_it100/l1h_it100_gap2m_through.gif): same flight as the 2 m mp4, real speed.
- [l1h_it100_gap2m_through.mp4](l1h_it100/l1h_it100_gap2m_through.mp4): 2 m gaps: 5 of 5 pairs threaded, lap 3.75 s (teacher_long: 4.70 s round the outside). Rare: one of 7 successes in 256 flights on this course; all 7 thread all 5 pairs.
- [l1h_it100_gap2m_typical_crash.mp4](l1h_it100/l1h_it100_gap2m_typical_crash.mp4): what usually happens on 2 m gaps: threads the first pair, then hits the yellow pole after gate 2 at 1.59 s (median crash; 97% of flights crash).
- [l1h_it100_gap3m_through.mp4](l1h_it100/l1h_it100_gap3m_through.mp4): 3 m gaps: 5 of 5 threaded, lap 3.59 s. Median success (142 of 153 successes on this course thread all 5; 60% of flights succeed).
- [topview_gap2m_teacher_long_vs_l1h_it100.png](l1h_it100/topview_gap2m_teacher_long_vs_l1h_it100.png): top view, same 2 m course: red teacher_long (around every pair), green l1h it100 (straight through every pair).

### l1h_it200/

l1h iteration 200 (copied 14:33). Threads but crashes even more: 0 of 256 successes on the 2 m test course variant 0 (so no 2 m success clip), 2.7% success over all 2 m courses, 15% on 3 m, 0 of 100 on 24 gates; 95-98% of flights hit a pole. M1 Pro.

- [frames_checked_through_3m.png](l1h_it200/frames_checked_through_3m.png): frames of the 3 m clip at 1.03 s and 2.15 s flight time: entering the first gap, and between the red (left) and purple (right) poles of the third.
- [l1h_it200_gap2m_typical_crash.mp4](l1h_it200/l1h_it200_gap2m_typical_crash.mp4): 2 m gaps, typical flight: threads the first pair, then hits a pole at 1.52 s (100% of flights on this course crash).
- [l1h_it200_gap3m_through.mp4](l1h_it200/l1h_it200_gap3m_through.mp4): 3 m gaps: 5 of 5 threaded, lap 3.58 s. Median success on this course (85 of 86 successes thread all 5; 34% of flights on this course succeed).
- [topview_gap3m_teacher_long_vs_l1h_it200.png](l1h_it200/topview_gap3m_teacher_long_vs_l1h_it200.png): top view of the 3 m course: red teacher_long (around), green l1h it200 (through every pair).

### l1h_it300/

l1h iteration 300 (copied 14:47). Same picture: threads 52-99% of the pairs it reaches, but 96-98% of flights on 1.2-2 m gaps hit a pole, 34% success on the 3 m course variant 0, 0 of 100 on 24 gates. M1 Pro (shared with a training run).

- [frames_checked_through_2m.png](l1h_it300/frames_checked_through_2m.png): frames of the 2 m through clip at 1.65 s and 3.32 s: between yellow/green, then red/purple poles.
- [l1h_it300_gap2m_through.gif](l1h_it300/l1h_it300_gap2m_through.gif): same flight, real speed.
- [l1h_it300_gap2m_through.mp4](l1h_it300/l1h_it300_gap2m_through.mp4): 2 m gaps: 5 of 5 threaded, lap 3.68 s. One of only 2 successes in 256 flights on this course.
- [l1h_it300_gap2m_typical_crash.mp4](l1h_it300/l1h_it300_gap2m_typical_crash.mp4): 2 m gaps, typical flight: hits a pole of the first pair at 1.07 s (99% of flights on this course crash).
- [l1h_it300_gap3m_through.mp4](l1h_it300/l1h_it300_gap3m_through.mp4): 3 m gaps: 5 of 5 threaded, lap 3.64 s; median success (85 of 88 successes thread all 5).
- [topview_gap2m_teacher_long_vs_l1h_it300.png](l1h_it300/topview_gap2m_teacher_long_vs_l1h_it300.png): top view, same 2 m course: red teacher_long, green l1h it300 (one of its 2 successes).

### l1j_it100/

l1j iteration 100 (copied 15:15; run still going, ETA ~17:00, not followed further). Mostly around again: 0.2-1.9% through on the test courses, 84% success on 2 m, but very slow (laps ~7.5 s against teacher_long's 4.7 s: it is being pulled toward a 12 m/s scripted pilot); 1 of 100 on 24 gates. M1 Pro.

- [frames_checked_through.png](l1j_it100/frames_checked_through.png): frames of the best-case clip at 3.00 s and 4.18 s flight time: between the yellow (left) and green (right) poles, then between red (left) and purple (right).
- [l1j_it100_gap2m_around.mp4](l1j_it100/l1j_it100_gap2m_around.mp4): 2 m gaps, typical flight (median success threads 0 of 5): around every pair, slowly.
- [l1j_it100_gap2m_through2of5_bestcase.mp4](l1j_it100/l1j_it100_gap2m_through2of5_bestcase.mp4): best case, not typical (2 of 198 successes on this course thread 2 pairs, 10 thread 1): threads the pairs after gates 2 and 3 at about 11-12 m/s (6.0 s and 8.4 s in the video), around the other three.
- [topview_gap2m_teacher_long_vs_l1j_it100.png](l1j_it100/topview_gap2m_teacher_long_vs_l1j_it100.png): top view, same 2 m course: red teacher_long, green l1j it100 typical flight.

## Not done / how to continue

- l1j was filmed only at iteration 100; it runs to ~17:00. The scratch pipeline that made these folders is in
  `/private/tmp/claude-501/s/174819455354/scratchpad/gapvid/` (`do_ckpt.sh RUN --videos --video-widths 2` copies `runs/RUN/last.pt`,
  evaluates and renders on the M1 Pro and writes `media/gaps/RUN_itN/`; `make_readme.py` rewrites this README). The scratchpad may be
  cleared on reboot.
- `teacher_long_before/teacher_long_24gates_hard_seed12345_ep17.mp4` is the same flight as `media/3plus_gates/24_gates_hard.mp4`
  (re-rendered so the folder is self-contained, 27 MB); drop it if space matters.
