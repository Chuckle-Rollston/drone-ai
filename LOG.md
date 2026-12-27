# LOG

## 2026-12-17 17:55 AEDT - start
**Machine:** MacBook/Mac with Apple M4 Max (12P+4E CPU cores, 40-core GPU), 64 GB RAM, 250 GB free disk. **No NVIDIA GPU, no CUDA.**
**Toolchain:** Python 3.12 venv in `.venv` (uv), PyTorch 2.15 with MPS, ffmpeg present.
**Micro-benchmark:** 250 small tensor ops take 1.7 ms on MPS at 16,384 envs, 3.3 ms at 65,536; CPU takes 17 ms at 16,384.

**Decision: own simulator in pure PyTorch, sim + PPO both on MPS.** Isaac/rl_games need CUDA. Pure torch also runs unchanged on a CUDA box later.

### Plan
1. Physics engine (`dronerl/physics.py`) + tests.
2. Course geometry, strict gate checks, collisions (`dronerl/course.py`) + tests.
3. Batched ray-cast camera (`dronerl/render.py`) for replays and the vision student.
4. Env + PPO, train stage 1: no obstacles -> curriculum -> full randomisation.
5. Replay review for reward hacks, fix, retrain.
6. Stage 2: distil teacher into camera + IMU student (only if stage 1 is reliable).
7. Evaluation script (100 episodes), README, REPORT.md, replay video.

### Interpretations of the brief
- "Success" = gate 1, then gate 2, both in the right direction, then 0.5 s of further flight without a crash (otherwise diving through gate 2 into the ground would count).
- Flying past a gate plane outside the frame ends the episode as a miss.

## 2026-12-17 17:55 - research done, modules in progress
- Airframe constants: Sun 2022 (arXiv 2109.01365) 5-inch quad: 0.75 kg, I = diag(2.5, 2.1, 4.3)e-3, kf 1.51e-6, km 2.37e-8, 8.5 N/rotor, linear drag (0.26, 0.28, 0.42) kg/s. Motor lag 25-39 ms (NeuroBEM, Agilicious, MonoRace). Cross-check: MonoRace's identified kf gives about the same value.
- Latency caution: Agilicious' published 40 ms command-to-force figure may already include motor lag, so the two are not simply added.
- PPO references: Swift, Geles 2024, TU Delft optimal_quad_control_RL (default branch MIT). Our reward (progress + gate + crash + view term) follows the same shape.
- Student plan: 64 px camera + gyro + previous actions, CNN + ~32-step memory, DAgger. Xing 2024 reports success strongly depends on history length.
- Licences: only published constants used so far, no code copied. Avoid Agilicious code (restricted) and TU Delft icra2025 branch (GPL-3.0).
- Env, PPO, evaluator, train script written; not yet run (waiting for physics + course).

## 2026-12-17 18:04 - all modules in, stage 1 training started
- Tests: physics 50, course 40, renderer 15, all passing.
- Physics: explicit midpoint at 2 ms, 6:1 sustained thrust-to-weight (4.3-7.2 randomised), 20 ms latency, 30 ms motor lag.
- Env + PPO measured at ~270k env steps/s with 8192 envs, ~3 GB total memory.
- **Mistake:** run s1a was launched ~3 min before the last save of physics.py, so its exact physics version was unknown. Discarded (4 min lost; it had reached 75% success without obstacles) and restarted as s1b. Every run now stores its commit and a source copy in runs/<name>/src.
- Known limits: no ground contact model, no propwash, battery/wind/noise levels are assumptions.

## 2026-12-17 18:10 - curriculum stall found and fixed (s1b -> s1c)
- s1b matched the discarded s1a exactly at iteration 140, so the late physics.py save had not changed behaviour after all.
- s1b stalled at difficulty 0.06, ~73% success. Deterministic eval: 100% at difficulty 0, 62% at 0.06, 0% at 0.3.
- Cause: obstacle features are constant (zero) at difficulty 0, so the running normaliser gave them near-zero variance; the first obstacle became saturated +-8 inputs and upset the controller. Fix: obstacle and one-hot features skip normalisation (they are hand-scaled).

## 2026-12-17 18:18 - REWARD HACK 1: "success" that crashes a moment later (s1c stopped)
- Found by an independent code review plus extended rollouts: success ended 0.5 s after gate 2, so the policy dived through gate 2 in an unrecoverable state. Extending the window by 0.25 s took "success" at difficulty 0 from 100% to 0%. All success figures before this entry are invalid. Example kept at runs/s1c/exploit_example.pt.
- Fix: success now needs gate 2, then at least 0.5 s, speed < 3 m/s and altitude > 0.5 m. After gate 2 the progress reward is replaced by a braking term; arena lengthened from 34 to 46 m to give room to stop. Lap time is still start to gate 2.
- Also fixed: crash/miss penalty 12 -> 20 and smoothness cost 0.02 -> 0.004 (noisy early flight could cost more than crashing); curriculum is judged only on episodes at its hardest level (the mixed figure overstated it, 78-81% vs 61%); diverged state counts as a crash; checkpoint selection uses its own seed.
- New regression tests cover the exploit.

## 2026-12-17 18:34 - check-in: s1d stuck, replaced by s1e
- s1d after 620 iterations: 0% success, mostly timeouts. The drone hovered in front of gate 1, because a crash penalty of 20 from the start made trying worse than waiting.
- Fix: crash penalty starts at a quarter and reaches full size at difficulty 0.3; entropy bonus 0.003 -> 0.005. Memory ~3 GB, no resource issues.

## 2026-12-17 18:43 - check-in: s1e learning; student pipeline smoke-tested
- s1e: 0% -> 96% success at difficulty 0 by iteration 140 (strict success rule), curriculum at 0.18 by iteration 370, lap ~1.5 s.
- Student (camera + IMU, CNN + GRU, DAgger) runs end to end: ~2.5 s/iteration at 1024 envs sharing the GPU, ~8 GB. Not trained for real yet.
- Sample images showed gate 1 only ~5 px wide and colours randomised too hard. Changed to 96 px, 100 deg lens, appearance randomisation 0.3.

## 2026-12-17 19:09 - check-in: s1e too slow, bang-bang control; s1f started
- s1e after ~1500 iterations: curriculum 0.46. Best checkpoint on 1000 fresh episodes at full difficulty: 29.8% success, 69.0% crash, lap 1.91 s. Failures: gate frame 247, cylinder 241, box 175.
- Problem: action std grew from 0.33 to its cap of 1.0. Actions are clipped to [-1,1], so excess noise was nearly free and the entropy bonus won. Throttle saturated 71% of the time, rates 48%: unrealistic control and a noisy learner.
- Fix: entropy 0.005 -> 0.0005, std capped at 0.4, smoothness cost 0.004 -> 0.015 (ramped with the curriculum). Trained from scratch, since the old means are saturated.

## 2026-12-17 19:19 - s1f -> s1g
- s1f solved difficulty 0 (99.5%) but its noise fell to the 0.08 floor. Resumed as s1g from iteration 400 with a std floor of 0.15 and entropy 0.002 so it keeps exploring.

## 2026-12-17 19:27 - s1g -> s1h, curriculum bug fixed
- Bug: just after a difficulty step no episode had finished at the new level, so its success was recorded as 0 and dragged the average down. Those samples are now skipped. Step-up threshold lowered to 0.70 so more training happens at full difficulty. Resumed from s1g (difficulty ~0.2).

## 2026-12-17 19:58 - check-in: s1h at full difficulty, 84%
- s1h running (iteration ~1250 of 6000), curriculum reached 1.0 at ~1140. Deterministic eval at full difficulty rose 58 -> 67 -> 75 -> 82% over successive evals; 84% on 500 fresh-seed episodes, lap 1.83 s avg. Failures: cylinder 39, gate frame 22, box 14, ground 2, bounds 2, missed 1.
- Control quality: rates saturated 8% of steps (was 48%), mean action change 0.031 per step. Throttle is saturated 80% of steps, expected for time-optimal flight.
- Replays reviewed (one median, one failure): physically plausible, controlled recovery after gate 2, no clipping. Max speed 26.5 m/s.
- **Problem for stage 2:** at full throttle the nose is so far down that a 20-25 deg camera sees mostly floor. Plan: after s1h, fine-tune a vision-friendly teacher with a steeper camera and a much stronger keep-the-gate-in-view cost, and distil that one.
- Resources: ~3 GB of 64 GB used. Next: let s1h finish (learning rate decays from iteration 3000).

## 2026-12-17 20:29 - check-in: s1h plateaued at ~85%, fine-tuning for reliability (s1i)
- s1h best checkpoint, 2000 fresh episodes at full difficulty: 84.7% success, 15.3% crash, lap avg 1.81 s, best 1.40 s. Failures: cylinder 134, gate frame 95, box 63, bounds 9, ground 6. Saved as checkpoints/teacher_fast.pt.
- Evals bounced between 80% and 86% from iteration ~1300 to 2450, so stopped early.
- Reasoning: with gamma 0.995, being 0.2 s slower costs about as much as a 7% crash risk, so the policy rationally gambles on speed. s1i resumes from the best checkpoint with gamma 0.998, crash penalty 30, learning rate decaying from iteration 500.

## 2026-12-17 21:00 - check-in: s1i 89.1%, failures are layout-specific; s1j started
- s1i best, 2000 fresh episodes (seed 2, same as the s1h figure): 89.1% success, 10.8% crash, lap avg 1.90 s (was 84.7%, 1.81 s). Another seed with 4000 episodes gave 87.8%, so treat it as 88-89%.
- Diagnosis (4000 episodes): 10.4% fail both with and without random pushes; two policies fail on the same layout 5.5% of the time vs 1.8% if independent. No single factor (gate angles, height, mass, wind) explains it. So: systematic planning errors on certain layouts. Whether a few layouts are dynamically infeasible is not established.
- s1j = s1i + shared obstacle encoder (grafted with zero init, outputs verified bit-identical at start) + 50% chance of re-flying a failed layout (excluded from the curriculum statistic) + action noise annealed to 0.1 late in training. gamma 0.998, crash penalty 30.

## 2026-12-17 21:33 - check-in: s1j flat at ~89%, consolidating early (s1k)
- s1j best on 2000 fresh episodes: 88.9%, lap 1.92 s. No measurable gain over s1i (89.1%) yet.
- Checked a suspicious gap (training ~91% vs eval 86-89%). 4000-episode evals: 89.0% without noise, 89.3% with full noise; rolling auto-reset mode gives 88.6% / 88.9%. Evaluation and training conditions agree; the spread is checkpoint-to-checkpoint wobble at a high learning rate.
- s1k: resume s1j, decay learning rate and noise immediately over 1500 iterations, entropy bonus off. Memory ~5 GB.

## 2026-12-17 22:04 - check-in: s1k 92.2%, camera-friendly teacher queued (s1v)
- s1k best so far (iteration ~500 of 1500), 2000 fresh episodes: 92.2% success, 7.8% crash, lap avg 1.80 s, best 1.35 s. Lower learning rate and noise help both success and speed.
- Gate centre inside a 100 deg camera view for this policy: 53% of the time at 25 deg tilt, 68% at 40, 71% at 45, 75% at 55. Chose 45 deg (a steep racing setup).
- s1v: fine-tune of s1k with a view cost once the gate is more than 40 deg off axis (k_view 0.15). Starts automatically when s1k ends.

## 2026-12-17 22:34 - check-in: s1k still improving
- s1k iteration ~1160 of 1500: selection evals 90-93%, lap ~1.75 s. s1v queued behind it. ~5 GB used, no problems.
- Delegated the optional imitation support (demo format, loader, behaviour cloning) to a subagent, CPU only.

## 2026-12-17 22:59 - imitation support done
- Demo format, loader, CSV import, behaviour cloning. 300 synthetic demos from the 85% teacher give a clone with 57-61% success. No human log has been tested.
- PPO fine-tuning of the clone made it worse (4-52%). Likely cause: untrained critic. Added --critic-warmup to train.py, not yet tested.
- Fixed: on CPU, recorded episodes had a wrong "live" mask (in-place update of a stored tensor). GPU results were unaffected.

## 2026-12-17 23:00 - MILESTONE: stage 1 teacher at 96.0%
- checkpoints/teacher.pt (s1k): 10,000 fresh episodes over two seeds at full difficulty: 96.0% success, 4.0% crash (95.7% and 96.2%), lap avg 1.73 s, best 1.25 s, max speed 29 m/s. Rates saturated 6% of steps, action change 0.032 per step.
- Remaining failures split about evenly between gate frame, cylinders and boxes.
- s1v (camera-friendly fine-tune) running.

## 2026-12-17 23:34 - check-in: camera-friendly teacher works, distillation queued
- s1v (iteration ~710 of 1200): next gate inside the camera view 92% of the time at 45 deg tilt (was 71%), same lap time ~1.74 s. Success 90.9% on 1000 episodes mid-run.
- Distillation at 96 px smoke-tested; s2a queued to start when s1v ends.

## 2026-12-18 00:14 - check-in: teacher_vision 96.0%, student s2a -> s2b
- checkpoints/teacher_vision.pt (s1v): 5000 fresh episodes: 96.0% success, 4.0% crash, lap avg 1.74 s. Keeps the gate in view 92% of the time.
- Student s2a, iteration ~270, no teacher help: gate 1 in 54-59% of episodes, full success ~6%, improving. 3.5 s per iteration, ~18 GB, 40% memory free.
- Its 6000-iteration schedule would finish too close to the deadline. s2b resumes at iteration 400 with 3800 iterations and 8 instead of 4 minibatches per epoch.

## 2026-12-18 01:01 - check-in: student at 40% and rising; robustness sweep; README
- s2b selection evals (512 episodes, full difficulty): 23, 22, 40%. Training figure ~55% (includes easier levels). ~11 GB, 52% memory free.
- Robustness (2000 episodes each, teacher): baseline 95.8; latency 35 ms 95.5, 50 ms 90.8; motor lag 50 ms 96.4; mass +15% 94.3, +30% 86.4; thrust -15% 94.5, +15% 90.5; drag x2 83.5; wind x2 89.8; rate gains -30% 95.8. teacher_vision is within about 2 points everywhere. Drag is the weakest point. Verified that the delay buffer really applies the longer latencies.
- README and requirements written.

## 2026-12-18 01:41 - check-in: student 48%
- s2b at iteration ~1300 of 3800: selection evals 40, 42, 46, 48%. Failures are mostly gate-frame contact (164 of 264), so precision in locating the gate is the limit, not obstacle avoidance. Action loss still falling (0.0112). Decision: leave it running.
- ~12 GB, 50% memory free.

## 2026-12-18 02:21 - check-in: student run
- s2b selection eval: success 0.547, lap 1.717 s
- s2b selection eval: success 0.555, lap 1.722 s
- s2b selection eval: success 0.602, lap 1.727 s
- it 2030 t 7170s beta 0.00 act 0.0089 aux 0.0039 succ 0.758 g. Healthy, left running.

## 2026-12-18 03:01 - check-in: student run
- Checked the gap between the student's training figure (~75%) and evaluation (~61%): rolling evaluation gives 61% at full and 89% at half difficulty, so the gap is the easier training mix, not a bug.
- s2b selection eval: success 0.629, lap 1.725 s
- s2b selection eval: success 0.662, lap 1.722 s
- s2b selection eval: success 0.703, lap 1.738 s

## 2026-12-18 04:25 - check-in: student 78.6%, one more consolidation run (s2c), report drafted
- s2b finished at 04:06. checkpoints/student.pt, 4000 fresh episodes (seeds 11, 12): 78.0% and 79.1%, lap avg 1.72 s. Half difficulty: 93.9% (1000 episodes). It was still improving, so s2c resumes it for 1200 iterations at learning rate 2.5e-4, due ~05:25. ~11 GB.
- 100-episode evaluations (seed 1): teacher 98%, teacher_vision 98%, student 82%. Saved in results/.
- Student replays reviewed (best, median, failure): physical, controlled stop; the failure clips a cylinder that hid gate 2.
- **Drag matters more than expected.** Half drag on all axes: teacher 86.9%, student 45.3%. Double drag: student 42.1%. Without axial drag: 76.2% / 34.0%. Axial drag is partly an assumption, so this is the main sim-to-real risk. See results/drag_dependence.txt.
- Critic warm-up tested on the behaviour clone (2048 envs, CPU, 60 warm-up iterations): 62.8% falls to 26.8% (default settings) and 7.4% (gentle settings) once the actor trains. So an untrained critic was not the (only) cause.
- Mistake: first launch of that test failed on zsh word splitting, rerun under bash.
- Next: evaluate s2c on fresh seeds, finish the report.

## 2026-12-18 05:27 - s2c finished: no measurable gain, final state
- s2c best, same 4000 layouts as s2b (seeds 11, 12): 79.8% and 78.5%, mean 79.1% vs 78.6%. Within chance (about +-1.8 points). The student has levelled off at ~79%.
- Decision: keep s2b as checkpoints/student.pt, since its replays and robustness sweep are already done.
- All 155 tests pass. REPORT.md finished. Nothing left running.

## 2026-12-18 08:20 - long courses (3+ gates), branch long-courses
- New course type `dronerl/track.py`: any number of gates (3-12 in training), turns up to 70 deg, gates 1.2-4 m high, ~3 obstacles per leg. Policies see the next two gates and the obstacles of two legs in the old observation format, so old checkpoints run unchanged. Two-gate results are bit-identical.
- Untrained on them (500 episodes): teacher 100% on easy 3-gate courses, 2.2% at full difficulty. Student 0%.
- l1a: fine-tuning teacher_vision on long courses (2500 iterations, ~2.2 h). Full-difficulty evals: 4.9, 8.8, 14.0, 22.8, 35.3% (chance per gate 60 -> 86%) by iteration 500.
- Independent review: no loopholes, collision shortcut matches brute force. Fixed for later runs: biased curriculum statistic after a step up, critic warm-up at the resumed minimum learning rate.
- Monitoring mistake: a watcher followed the launching shell instead of the training process and reported early. Training was never interrupted.
- media/3plus_gates made from iteration 200 of l1a with scripts/make_long_media.py; to be remade when l1a ends.

## 2026-12-18 10:25 - l1a finished: 87% on 3-12 gate courses
- l1a ended at 09:57 after 2500 iterations. Last eval (training seed 777) was its best: 85.8%; best.pt and last.pt are the same weights.
- Fresh seeds, full difficulty, random 3-12 gate courses, 2000 episodes each: seed 11 87.8%, seed 12 86.0% (crash 12-14%, timeouts 0). Each gate is passed 98% of the time, 0.88 s per gate.
- By course length (both seeds): 3 gates 94-98%, 6 gates 91%, 9 gates 83-87%, 12 gates 75-79%. Fixed 12 gates (1000 episodes, seed 13): 100% easy, 79.7% hard.
- 24 gates (twice the training maximum): 60.5% hard, 55.7% easy. Easy is lower because on courses this long the generator forces 70 deg turns everywhere to fit the arena, and the drone flies faster without obstacles (0.71 s per gate); 433 of 443 failures are gate-frame hits. 0.974^24 = 53%, so it is per-gate error adding up, not a single failure mode.
- The noise dependence seen at iteration 1300 (mean policy 52% vs noisy 66%) went away once the noise and learning rate decayed, as expected.
- Saved as checkpoints/teacher_long.pt; results in results/teacher_long_*.json.
- The shortest-path comparison (worktree agent-a0be78ec7def1a8a4) started from this checkpoint at 09:57 and runs until about 15:00.
- media/3plus_gates remade from teacher_long.pt (26 min alongside the path run): now every setting has a success video, including 12 and 24 gates hard (82% and 59% of 100 sampled courses). Frames checked.

## 2026-12-18 10:30 - themed courses merged into long-courses
- Merged worktree-agent-a973c213831c2f7c8 (82504d8): courses from geometry in JSON files with a rule check and pictures (dronerl/courses.py, scripts/make_courses.py, media/courses/), and optional rainbow gates with symbols (`--marks`, off by default). Clean merge; 183 tests pass. teacher_long.pt on seed 11 still gives 87.8%, so nothing changed for existing courses.
- teacher_long.pt on the seven themed courses (500 episodes each, seed 21, full randomisation; in brackets the half-trained l1a copy the course agent used): sprint 8 gates 93.2% (78), hairpins 14 gates 90.0% (26), zigzag 12 gates 85.6% (51), slalom 10 gates 82.4% (34), stairs 9 gates 78.8% (38), spiral 18 gates 76.6% (49), oval 14 gates 69.2% (51).
- Not merged yet: the shortest-path reward (waiting for its comparison runs, ~15:00) and tilted/horizontal gates (worktree-agent-ae212113065ec7e23, built on the themed-course branch; its training run t1a is queued after the path runs).

## 2026-12-18 11:15 - teacher network and physics randomisation (worktree agent-abf8d59ab7ad92b4f): gap baseline, l1b started
- Physics (commit 48ca5ab, opt-in, defaults bit-identical): latency that moves during the flight (`latency_walk` 4 ms stationary std,
  `latency_tau` 0.5 s, `latency_jitter` 2 ms per step, inside 10-30 ms, commands kept in order) and wide thrust-to-weight
  (`tw_range=3,10`, log-uniform; rate gains and pack resistance follow the airframe; not an observation). `--phys` in train/evaluate.
- Gap test (scripts/gap_test.py, courses in media/courses/gaps/): 6-gate courses, two cylinders flanking the straight line of each of
  legs 2-6. teacher_long.pt, 2 x 2000 episodes (seeds 11, 12): **0.0% of pairs flown through, at every width (1.2, 1.5, 2, 3 m)**;
  it always goes round (median 2.3-3.0 m off the gap centre). Lap 4.51 / 4.57 / 4.66 / 4.87 s against 3.66 s on the same courses
  without obstacles, so wider pairs cost more. Odd side result: without obstacles it crashes 14% (gate frames), with them 3%.
- teacher_long under the new randomisation: long courses seed 11/12 55.4 / 54.9% (nominal 87.8 / 86.0%); fixed 35 ms 85.3 / 84.5%,
  50 ms 71.9%; two-gate course 36.6% (it has forgotten the two-gate task).
- New relational encoder (dronerl/ppo.py RelationalEncoder, `--obst-enc rel`), gap curriculum (`--track gap_share=0.15`).
  teacher_long's pooled encoders were swapped for the relational one with scripts/fold_encoder.py (fit to their outputs, relative
  error 1.7%, mean action difference 0.02): runs/l1b_fold/folded.pt, 83.0% on long courses seed 11 against 87.8% for the original.
  So the swap itself costs about 5 points that fine-tuning has to win back.
- Started l1b 11:05 (PID 80856), alongside p1 and s2d: resume folded.pt, `--obst-enc rel --long --iters 1000 --start-difficulty 1.0
  --up 0.6 --critic-warmup 20 --lr-decay-from 300 --final-std 0.1 --retry 0.5 --lap-weight 0.1 --gap-eval 256 --max-rss-gb 20
  --track gap_share=0.15 --phys latency_walk=0.004 latency_jitter=0.002 tw_range=3,10 --set gamma=0.998 r_crash=30 k_view=0.15`.
  ~60-100k steps/s while shared. Control l1c (same, old pooled encoder, resume teacher_long.pt) chained after it with after.sh (PID 81000).
- Checkpoint selection for these runs: `--lap-weight 0.1` (twice the old 0.05).
- Mistake: first fold launch failed on zsh word splitting of $PHYS; relaunched under bash.

## 2026-12-18 12:05 - gaps: diagnosis, obstacle-aware reference path, l1d started (worktree agent-a59baf81121dc9d1a)
- Owner's request: the drone goes round pairs of poles instead of between them (media/3plus_gates/24_gates_hard.mp4); make it take the shortest path.
- Reproduced the video flight (teacher_long.pt, seed 12345, 100 courses of 24 gates hard): 59% success, median episode 17, lap 21.82 s, as in the README.
- **Diagnosis (teacher_long.pt):**
  - Training layouts are full of gaps: at difficulty 1, 31% of legs have two obstacles flanking the straight line with the line itself
    clear (median gap 2.5 m, 10-90% 1.6-3.9 m); 55% of legs have the line blocked. So "gaps never occur in training" is false.
  - In those training-distribution gaps (1024 random hard courses, seed 11, 4309 pairs reached) it flies between the two obstacles
    0.0% (gaps < 2 m), 0.2-0.3% (2-6 m) and 1.4% (> 6 m). It is a categorical habit: go round the whole cluster.
  - Gap test, obstacles hidden from the policy (it believes the course is empty): it flies through 81-98% of pairs and the lap drops
    from 4.5-4.9 s to 3.5-3.6 s, but crashes into cylinders on 50-97% of courses, because its unaware racing line passes 0.3-0.9 m off
    the gap centre. With the gap visible its own lines scatter only ~0.3 m, so a 2-3 m gap is a small risk; by the reward's own
    numbers (detour ~0.24 s = ~3.5 reward; crash ~100) threading pays above ~3.5% crash risk per gap, which only the 1.2 m gaps approach.
  - The classifier in gap_test agrees with plotted flights (no bug).
  - Conclusion: a learned local optimum, not missing data or a detection bug. Progress toward the gate is potential-based, so a detour
    costs only time; PPO with std ~0.1-0.2 never samples a line through a gap, so the critic never learns it is safe.
    (Whether the pooled obstacle encoder can represent a gap is not tested separately; l1b's relational encoder has not changed it so far.)
- New `dronerl/refpath.py`: shortest route in plan view through every gate opening, around obstacles inflated by 0.27 m
  (visibility graph over circumscribed polygons, DP over portal points). Tests against closed-form tangents, a grid search and brute force.
  On random hard courses the reference is only 0.1% longer than the straight gate-to-gate line (the gaps are wide enough).
  24-gate video course: reference 323 m; flown ~374 m (whole flight); teacher_long's median distance from the reference on random
  hard courses is 1.8 m (90th percentile 3.7 m).
- New reward term `k_xt` (default 0 = unchanged): cost per step per metre beyond `xt_free` from the reference route of the current leg.
  Not potential-based, so a detour round a gap costs reward directly. Track keeps the route per layout (computed when the bank is
  renewed, ~14 s per 16k layouts).
- Killed the l1c queue (after.sh PID 81000; l1c had not started) to give the owner's request the slot, as agreed.
- Started l1d 12:00 (PID 86337) alongside p1, l1b and s2d: resume teacher_long.pt, `--long --iters 1000 --obst-enc --start-difficulty 1.0
  --up 0.6 --critic-warmup 20 --lr-decay-from 300 --final-std 0.1 --retry 0.5 --lap-weight 0.1 --gap-eval 256 --max-rss-gb 20
  --track gap_share=0.15 --set gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.03 xt_free=1.0`. Default physics (as teacher_long). ~7.5 s/iteration, ETA ~14:10.

## 2026-12-18 12:17 - l1d stopped at iteration ~125, l1e started (cross-track reward + mid-course starts)
- l1d iteration 100 (k_xt alone): full-difficulty eval 74.7% (teacher_long ~86%), gap test 2 m: 0.0% through. Random hard courses
  (256, seed 11): through 0.3% (unchanged), flown/shortest 1.128 (teacher_long 1.146), cylinder crashes up (33 of 71 failures).
  So the dense penalty only pulls the detour tighter round the outside of the pair: going from "round" to "through" cannot happen
  by small changes, because every path in between runs into the obstacle. The decision must be made upstream, and the policy
  never sees what happens between the poles.
- Mistake in the plan: a dense cross-track term alone could not have worked, for that reason. Stopped l1d (PID 86337) at ~12:16.
- New `mid_start` (EnvCfg, off by default): a share of training resets start in flight on the reference route of a random leg
  after the first, 5-60% along it, at 6-14 m/s, with earlier gates counted as passed. The policy then experiences lines between
  obstacles and the critic learns their value. Training statistics (lap, success) include these shorter episodes; evaluation does not.
- Started l1e 12:17 (PID 88832): as l1d plus `mid_start=0.3`. ETA ~15:00.

## 2026-12-18 13:01 - where the detour is decided; l1e stopped at ~175, l1f started
- l1e iteration 100: eval 73.1%, gap test 2 m 0.0% through; random hard courses through 0.4%, flown/shortest 1.127. No change.
- Probes with teacher_long on the gap courses, drone started in flight on the shortest route (scratch script midprobe.py):
  - started on the leg of the pair, 5-30% along it: through 100% (2 m and 3 m gaps), also with +-1 m lateral offsets and at 14-20 m/s;
  - started right at the exit of the gate before the pair: through 100%;
  - started 85-95% along the PREVIOUS leg (1-2 m before that gate): through 90-100%;
  - started 50-60% along the previous leg (~6 m before the gate): through 1-4%, 2.5-3.0 m off.
  So the policy threads gaps happily once it is lined up; the detour is decided 2-6 m BEFORE the gate that precedes the pair,
  while the pair is still shown in the "next leg" observation slots: it sets up its gate exit to the outside, then follows through.
  With the next leg's obstacles hidden it exits straight and goes through 92-97% of pairs (but crashes often, as it then sees
  them late).
- This explains why l1e's starts (only after the gate, on the route) taught nothing: the policy already threads from there.
- l1f (13:01, PID 93832): starts anywhere 0-95% along a leg (so also inside the decision window before a gate), +-0.5 m,
  10-20 m/s, 40% of resets; stronger cross-track term (k_xt 0.05, free 0.75 m); lr decay from 400. Same base as l1d/l1e otherwise.
  Stopped l1e (PID 88832).

## 2026-12-18 13:40 - l1f iteration 100; fallback prepared: the route as an input (not launched yet)
- l1f iteration 100: eval 73.5%, s/gate 0.86, gap test 2 m 0.08% through. Still nothing; stop rule: if still ~0% at iteration 300
  (~14:00), stop it and launch l1g.
- Prepared (coordinator's fallback): `EnvCfg.route_obs` (default 0, observation unchanged): the next N points of the obstacle-aware
  shortest route, every `route_step` m along it from the point nearest the drone, running on into the next leg, in the body frame /10,
  appended after all other columns (raw, not normalised; raw_from and every hard-coded column unchanged). `scripts/graft_route.py`
  widens teacher_long's first layers with zero weights (critic extras shifted). Checked: grafted net gives identical actions and values
  (test), and the same evaluation to the digit on 512 courses (seed 11). Policies carry the route settings in their checkpoint and
  evaluate() applies them. `--reset-std` in train.py raises the action std after loading.
- Planned l1g: resume runs/l1g/graft.pt (6 points, 2.5 m), l1f's settings plus `route_obs=6 route_step=2.5 --reset-std 0.3`,
  lr decay from 300, 1000 iterations.

## 2026-12-18 13:42 - l1f stopped at iteration ~205, l1g started (route as input)
- l1f iteration 200: eval 64.2% (falling: 73.5% at 100), gap test 2 m 0.0% through, cylinder crashes 11%. Random hard courses
  (256, seed 11): through 0.7%, flown/shortest 1.116, success 63%. Stopped early, before the iteration-300 rule: success was
  falling 10 points per 100 iterations with no sign of gap use, so the last 100 iterations were not worth 20 minutes.
- Started l1g 13:42 (PID 98626): resume runs/l1g/graft.pt (teacher_long + 6 route points every 2.5 m, zero-init), l1f's settings
  plus `route_obs=6 route_step=2.5 --reset-std 0.3`, lr decay from 300, 1000 iterations. ~6 s/iteration now that l1b has ended; ETA ~15:30.

## 2026-12-18 14:05 - the "go round" habit is an attraction to obstacles; l1h started (route tracker, obstacles hidden from the actor)
- l1g iteration 100 (route input): eval 56.2% (std 0.3 phase), gap test 2 m 0.0% through. Kept running.
- teacher_long with the next leg's obstacles revealed late (only once the next gate is within D m): D = 4 m still goes round
  (0.4-2.7% through); D = 2 m goes through 35-81% but crashes into the poles on 72-77% of courses: it still tries to go round.
- Gap test at wide gaps, teacher_long (512 each, seed 11): 5 m 0.0% through (3.97 m off centre), 7 m 0.6%, 10 m 22% with
  53% cylinder crashes. Plotted: with poles 5 m to either side of its line, it flies TO a pole and loops round its outside.
  So the habit is not gap avoidance at all but a reflex to pass every obstacle on its far side, even one well off the line.
  Fine-tuning the same network against it (l1d-l1g) has not moved it.
- l1h (14:04, PID 99662, alongside l1g in the slot l1b freed): the coordinator's planner + tracker split taken one step further.
  The actor gets the route points and NO obstacle features (`obst_obs=0`; the critic still sees them). Its obstacle avoidance
  is then the planner's route, and the network only has to follow it, which needs no jump over a valley: drifting off the
  route into a pole is punished gradually. Resume runs/l1h/graft.pt (= l1g's graft of teacher_long), 800 iterations,
  mid_start 0.2, otherwise as l1g without --reset-std.

## 2026-12-18 14:25 - l1g stopped at ~235
- l1g iteration 200: eval 50.5%, gap test 2 m 0.4% through with 23% cylinder crashes. Worse at every check; stopped (PID 98626).
  The route input alone did not make the network use it against its obstacle reflex.
- l1h at iteration 60: training success 23% (blind start), per gate 0.76 -> 0.79; slow but rising.
- Correction: the l1g stop above was at ~14:12, not 14:25.
- Zero-training probe: teacher_long flying "virtual gates" put on the route 6 m and 12 m ahead, obstacles hidden: through 98-99%
  but cylinder crashes 32-74% (2-3 m gaps). Not usable as it is; dropped.
- l1i (14:18, PID see runs/l1i): l1h's tracker set-up with a wider route margin and a tighter tracking term: `--track ref_inflate=0.5`
  (route keeps 0.5 m from obstacle surfaces, so gaps under ~1 m of free width are routed round), `k_xt=0.1 xt_free=0.3`,
  mid_start 0.4 at +-0.3 m, seed 1. In l1g's slot.

## 2026-12-18 15:05 - l1h, l1i stopped (flat); scripted route pilots; l1j started (BC toward a route tracker)
- l1h (obstacle-blind route tracker) iteration 300: eval 15.4%, 2 m gaps 88% through but 98% cylinder crashes; training per-gate
  flat at 0.79-0.82 from iteration 40 to 370. l1i (wider margin, tighter term) iteration 200: 10.5%, flat at 0.83. Both stopped:
  RL alone does not teach the grafted network to track the route.
- Scripted pilots (no learning), full difficulty:
  - dronerl/tracker.py RouteTracker: state feedback on the nearest route point (PD, speed lowered where the route bends), thrust
    mapping and drag compensation as in pilot.py. Usable on any state, so it can label the policy's own states (DAgger).
  - dronerl/pilot.py copied from the tilted-gate branch (agent-ae21..., read-only there) with a RoutePilot that plans its timed path
    through the route's corners. 2 m gap test (64): 100% success, 100% through, lap 8.3 s at 10 m/s cap (teacher_long 4.7 s).
    Random hard courses: 16-17% with the route 0.27 m off the obstacles (0.10 m spare for the drone: tracking errors under
    pushes and gusts hit the poles; checked that the route itself clears them), 44% with 0.45 m.
  - Mistake: a top-view plot made the route look as if it ran through poles; it was the neighbouring legs' routes and the scale.
    Checked numerically: clearance is 0.27 m as designed.
- BC regulariser (PPO.expert / bc_coef; generic "expert actions on visited states", weight per state) and train.py --bc-coef,
  --bc-until (linear fade), --bc-speed, --bc-gate (no imitation within 3 m of the next gate, where the tracker is weak).
- l1j (15:02, PID 5350): resume the route graft of teacher_long (obstacles visible), route margin 0.5 m (--track ref_inflate=0.5),
  BC toward RouteTracker at 12 m/s with weight 0.5 fading to 0 at iteration 400, k_xt 0.05 / 0.75 m, mid_start 0.2, lr decay from 400,
  1000 iterations. Starting BC loss 2.4 (the policy flies very differently from the tracker).
- Scripted pilot baselines (gap tests 1.2/2/3 m, 24-gate hard seed 12345, random hard) running into results/shortest_path/scripted_pilots.json.

## 2026-12-18 15:32 - scripted pilot baselines; l1j at iteration 200; l1k started
- results/shortest_path/scripted_pilots.json (full difficulty; gap tests 256 courses seed 11; 24-gate hard 100 courses seed 12345; random hard 256):
  | pilot | gap 1.2 m | gap 2 m | gap 3 m | gap lap | 24-gate hard | random hard |
  |---|---|---|---|---|---|---|
  | RoutePilot v_max 10, margin 0.45 | 85% | 100% | 100% | 8.3 s | 4% | 38% |
  | RoutePilot v_max 14, margin 0.45 | 51% | 97% | 98% | 6.8 s | 4% | 42% |
  | RouteTracker 12 m/s, margin 0.5 | 73% | 85% | 86% | 8.3 s | 0% | 11% |
  | teacher_long (for reference) | ~97%, 0% through | | | 4.5-4.9 s | 59% | 86-88% |
  All scripted pilots thread 100% of gaps but are slow and crash into poles on random hard courses (pushes, gusts, tight margins).
  None is a usable demonstrator for the full course; they are only usable as a direction label.
- l1j iteration 100/200: eval 30% / 43% on random hard (teacher_long 87%), gap 2 m through 1.0% / 0.5%; in-distribution through
  6.6% at iteration 100 (teacher_long 0.2%). Top-view plot of iteration 200 on the 2 m gap course: still loops round the pairs
  3 m wide. The BC loss falls to 0.09, but the mean over all states hides the few decision states.
- l1k (15:26, PID 7516; the 15:32 heading time above is approximate, l1j actually started 14:59): like l1j but BC weight 3.0 fading to 0 at iteration 600, imitation from 1 m before the gate
  (--bc-gate 1.0), gap_share 0.3, seed 2, 800 iterations. Tests whether a strong pull makes the policy thread at all.
- Stop rule for both: through < 5% on the 2 m gap test at l1j iteration 400 / l1k iteration 300.

## 2026-12-18 10:45 - old videos kept
- Owner's request: keep old mp4s to come back to. The first media/3plus_gates set (l1a iteration 200, commit d87be64), overwritten at 10:26, is restored to media/archive/3plus_gates_l1a_iter200/. From now on new media goes to new folders or file names; existing videos are never overwritten (rule added to AGENTS.md).

## 2026-12-18 13:50 - second machine: M1 Pro over SSH
- Owner's M1 Pro (16-core GPU, 16 GB, macOS 27.3), `charlesrollston@charless-MacBook-Pro.local`, key auth (this Mac's existing ed25519 key, added by the owner).
- Set up in ~/drone-ai-remote/gap: `git archive` of branch worktree-agent-a59baf81121dc9d1a (d664825, no mp4/gif), uv and CPython 3.12.11 copied from this Mac, venv from requirements.txt (torch 2.15, MPS available). Nothing else on that machine was changed.
- 211 tests pass there. teacher_long.pt, 512 long-course episodes, seed 11: M1 Pro 86.5% / Mac Studio 86.7%, identical lap times. Statistically equal, not bit-identical (different GPU generation; one chaotic episode). So pilots are only ever compared on the same machine, and each result notes its machine.
- Use: video rendering and evaluations (the gap-video agent), to keep this Mac's GPU for training. The owner's 64 GB M1 Max is to follow.

## 2026-12-18 14:05 - third machine: M1 Max over SSH
- Owner's M1 Max (32-core GPU, 64 GB, macOS 27.3), `charles@Noahs-MacBook-Pro.local`, key auth added by the owner. Possibly shared with another user: everything stays in ~/drone-ai-remote.
- ~/drone-ai-remote/student = `git archive` of the student branch worktree-agent-a28e3b679957f2a59 (dfe5674, no mp4/gif), uv + CPython 3.12.11 copied from this Mac, venv from requirements.txt (torch 2.15, MPS). 212 tests pass. teacher_long 512 long eps seed 11: 86.5% (same as the M1 Pro; Mac Studio 86.7%).
- Use: the numbered-gate counter student s2e, so it need not wait for s2d to finish here (~21:00). Handed to the student agent.

## 2026-12-18 14:40 - s2d stopped (owner's decision)
- Stopped s2d (student agent's worktree, PID 81630) at iteration ~475 of 1500, after 3 h. Training figures: two-gate 59-61%, long 14-17%; its last held-out check (iteration 300) was 39.5% two-gate against ~57% for student.pt under the same randomisation, and 3.9% on long courses. best.pt (14:10) and last.pt are kept in its runs/s2d.
- Reasons: it trailed student.pt; it distils teacher_long, which never threads gaps, so it would copy that habit; and it held ~24 GB and a GPU share needed by the gap-fix runs (l1g, l1h). s2e (numbered gates + counter) continues on the M1 Max from student.pt.
- Decision: the next student is distilled only from a teacher that passes the gap test.

## 2026-12-18 14:45 - GPU queue rearranged (owner's go-ahead)
- t1a (tilted gates, power loops, tight spirals; worktree agent-ae212113065ec7e23) started now at 14:38 instead of waiting: its after_all.sh (PID 74609, killed) waited for no train.py to run anywhere, which with the gap-fix runs could have been many hours. Launched `caffeinate -is sh scripts/tilt_runs.sh` there, unchanged settings (incl. r_timeout=30, no answer from the owner). ~8.4 s/iteration shared, 1500 iterations, ETA ~18:15 plus comparison and films.
- Path test p1 (worktree agent-a0be78ec7def1a8a4): the two seed-1 repeats (p1_control_s1, p1_path3_s1) moved to the M1 Pro so this Mac's queue ends after p1_path1_s0. Locally they are skipped with `done` marker files saying "moved to M1 Pro"; replace them with the real runs when copied back (the local p1_s1 comparison will be empty/invalid until then).
  On the M1 Pro: ~/drone-ai-remote/path = git archive of that branch, runs/p1_start.pt copied, venv linked to the gap copy's, `path_runs.sh --max-rss-gb 9` with the seed-0 runs marked done. ~10.8 s/iteration (16-core M1 Pro, 8192 envs), so ~2.4 h per run, ETA ~19:40 for both plus the seed-1 comparison. Results are statistically, not bit-for-bit, comparable with this Mac's (see 13:50).
- A fourth machine offered by the owner (2015 Intel MacBook Pro, i7-4980HQ, AMD R9 M370X, macOS 12.7) was not set up: current PyTorch has no Intel-Mac builds, so it would be CPU-only on an untested old torch.

## 2026-12-18 14:58 - live flying with the owner's radio (branch worktree-agent-a5e3a593097417757, not merged)
- Radio: the Jumper T-Lite was connected in EdgeTX "USB Joystick (HID)" mode when checked (ioreg: "Jumper TLite Joystick", VID 0x1209 PID 0x4F54, 1 ms USB polling, 19-byte reports: 24 buttons + 8 axes = channels 1-8). It has since been unplugged.
- Library: PySDL2 0.9.17 (CC0) + pysdl2-dll 2.32.10 (SDL2, zlib licence; the wheel also carries SDL2_mixer/image/ttf and their codecs, unused). Installed only into a new `.venv-fly` in the worktree (git-ignored); the main .venv is untouched. pygame (LGPL) and hidapi were the alternatives. On macOS SDL lists no generic HID joystick to a terminal program unless its GameController backend is switched off (`SDL_JOYSTICK_MFI=0`); with that the radio showed 8 axes.
- Rates: Betaflight's BETAFLIGHT and ACTUAL rate formulas (rc.c), defaults RC rate 1.0 / super 0.70 / expo 0 = 667 deg/s. The simulator's max_rate is 688 deg/s roll/pitch and 344 deg/s yaw. Decision: yaw beyond 344 deg/s is clipped (from 78 % stick at default rates) and the script says so; max_rate is not raised, because every policy was trained with it and recorded commands must stay in the action range.
- Throttle: by default the stick sets rotor speed between idle and full (as an ESC does), converted to the sim's thrust action (linear in rotor speed squared), so the quad hovers at ~32 % stick like a real 6S 5-inch. `throttle_curve: linear` maps the stick to the action directly (hover at ~17 %).
- Live sim (scripts/fly.py): RaceEnv with one env on the CPU, one radio sample per 10 ms step; the FPV picture (same ray-caster, torch.compile for the CPU, 640x480, nearest 6 gates / 8 cylinders / 4 boxes) is drawn in a second process. In one process a physics step waiting behind a 5 ms picture took 49 ms (both on torch's CPU thread pool), and the single-process window ran at 62-90 steps/s. Measured, headless, hard24 course, policy pilot: 100.0 steps/s with no catch-ups, step 1.5 ms, 100 frames/s, drawing 5.2 ms, radio sample to frame ready 7.1 ms mean (p95 7.5). In the early single-process window test SDL_RenderPresent took 2.9 ms on average on the Retina drawable (HiDPI is now off); display scan-out comes on top. Stick-to-photon with a camera: not measured.
- Test windows popped up on the owner's screen during the first window tests (14:40-14:45); all later runs were headless.
- Recording: demo format v2 (dronerl/flights.py): pose and commands as v1, plus the exact course arrays, the full QuadSim state and constants (new get_state/set_state/get_params), command history, gate counters, raw radio axes, wall-clock times, outcome. v1 files load as before; load_demo names the v2 reader for v2 files. The v1 motion and reversed-stick checks run on v2 too.
- Verified without a person: teacher_long.pt as a "pilot" whose commands are turned into raw radio axes (inverse rates and throttle curve) and back. The flight passes, saves and loads; replaying the commands reproduces the trajectory bit for bit; the rebuilt observations equal the live ones bit for bit; feeding the recorded raw axes to scripts/fly.py --headless --script gives an identical flight.
- Courses: media/courses/hard24.json = the 24-gate hard course of media/3plus_gates (seed 12345, env 17 of 100: re-run on MPS gave 59% and the 21.82 s median flight as in its README; it passes the rule check). media/courses/gaps/ copied from branch worktree-agent-a59baf81121dc9d1a.
- Training: `--demos DIR --demo-starts P` resets a share of episodes into recorded states on their course (rigid body, motors, rate controller and delayed commands copied; parameters, battery and wind from the normal randomised reset), weighted 5x in the 1.5 s before going through a gap; these episodes are kept out of the curriculum and success statistics (reported as demo_success). `--bc-coef W --bc-iters K`: DAPG-style action MSE on recorded states, annealed linearly to 0. TrackCfg.pad_gates lets 24-gate recordings share the state tensors with 12-gate training courses. CPU smoke run (256 envs, 2 iterations, policy flights): both paths run. No GPU run started.
- Check: teacher_long flown on 8 gap courses (1.2-3 m) went round every gap (0 gap crossings by the new detector), matching the gap test.
- 215 tests pass (32 new: rates and mapping against hand values, calibration, arming, reset switch, state round trip, replay, observation rebuild, gap geometry, demo resets, statistics, BC loss).

## 2026-12-18 15:15 - keep/discard, rewind, brake reminder; owner's first flights sorted
- Owner flew 16 flights on gap_1.2_v0 (default AETR profile, no calibration; fov 110, uptilt 30). Moved the 15 that did not succeed (7 HIT_GATE, 6 HIT_CYLINDER, 1 OUT_OF_BOUNDS, 1 disarmed) to flights/_discarded/gap_1.2_v0/ (moved, not deleted). The one success (20261218-150904_success.npz) loads and validates: lap 9.00 s, all 5 gaps threaded (gap detector), stopped properly (success registered 2.87 s after the last gate at 2.98 m/s, 1.15 m), top speed 12.5 m/s. The first OUT_OF_BOUNDS flight (all 6 gates, 5 gaps, then into the ceiling at 18 m/s) could be cut at its last gate with the new scripts/trim_flight.py instead.
- Training loaders (load_flights, train.py --demos) now read subfolders and skip any folder starting with "_".
- fly.py / LiveFlight: a finished flight freezes with its outcome and the choice keep / discard / rewind: roll stick right / left or pitch stick back held 0.4 s (after the sticks return to centre), Enter|S / Backspace|D / Z|Left, or optional radio switches (Profile.keep/discard/rewind, set by calibrate_radio.py; keep and discard may share a 3-position switch). Disarm or R takes the default: successes kept, everything else discarded. Nothing is written before the choice; --keep-discards writes discards to flights/_discarded/.
- Rewind (default 2 s, --rewind): exact recorded simulator state and env counters of that sample, later samples dropped, frozen for --countdown (1 s), then on. Tested: crash, rewind, different flying, a second rewind in flight, finish: the saved flight replays bit for bit and the rebuilt observations equal the live ones; also end to end through fly.py --headless with scripted sticks (gesture rewind, gesture keep). info has rewinds and rewound [[sample, samples before]].
- After the last gate the screen shows the finish rule (below 3 m/s, above 0.5 m, at least 0.5 s after the gate) with speed, height and a 0.5 s bar.
- 219 tests pass. All checks headless (no windows); the owner's running fly.py (PID 5489) was not touched and needs a restart to get the new controls.

## 2026-12-18 15:40 - merged the human-flight branch; one BC term for both expert sources; l1m prepared
- Merged worktree-agent-a5e3a593097417757 (13071c3: flights v2, demo starts, live RC flying) into this branch (a30c612).
  Conflicts in physics (both blocks kept: latency jitter + state snapshots), track (both cfg field sets), ppo, train, LOG, README.
- One BC term, PPO.bc_coef times (online + offline):
  - online: PPO.expert(env, obs) -> (actions, weights) on the states the policy visits (RouteTracker; train.py --bc-tracker);
  - offline: recorded (obs, action) pairs, PPO.bc_obs/bc_act (human flights via --demos, unless --bc-no-demos).
  - --bc-iters (alias --bc-until) fades the weight to 0; 0 keeps it constant.
  - Changed meaning: plain --bc-coef no longer turns on the tracker; l1j/l1k ran with the earlier code, where it did.
- Human weight: on the recorded states themselves (offline pairs, observations rebuilt by flights.observations with the run's
  route settings), not on demo-start episodes after the reset. Reason: once the policy acts, its state leaves the recorded
  trajectory within a few steps, and the human action for a different state is the wrong label. Recorded pairs are exact.
- Demo resets now also switch Track.ref to the recorded course (it was left at the random course's route). Tests: demo reset with
  route obs matches the observations rebuilt from the recording, other envs bit-identical; both BC sources combined. 251 passed.
- Human actions differ a lot from the teacher's on the same states: MSE 1.93 (thrust -0.67 +/- 0.09 vs teacher -0.08 +/- 0.41;
  pitch-rate std 0.02 vs 0.59; per-axis correlations 0.05-0.33). A smoke test with BC 0.5 on human actions took the grafted teacher
  from 88% to 1.4% in 3 iterations. With BC 0.05 it stays at 79% (256-env noise). So l1m uses BC 0.05 and relies on demo starts.
- l1m flights (copied to runs/l1m/demos/gap_1.2_v0, all from the owner, source=human, course gap_1.2_v0):
  20261218-150904_success, 20261218-152226_success, 20261218-152240_success, 20261218-152320_success, 20261218-152420_success
  (5 flights, 53 s, 4328 start states, 74% within 1.5 s before a gap). Crashed flights and _discarded not used.

## 2026-12-18 15:53 - l1j stopped at its stop rule; l1k gaps 100% through; l1m started (human demo starts)
- teacher_long per gap-test variant (512 episodes, seed 11): through 0% on variant 0 (the owner's gap_1.2_v0 course) and
  0.05-0.09% on variants 1-7, at 1.2/2/3 m. This is the baseline for the overfitting check of l1m.
- l1j iteration 300/400: eval 59% / 80.6% random hard, gap 2 m through 0.18% / 0.08%. Below the 5% rule: stopped at about iteration 405.
  BC toward the tracker at weight 0.5 does not change the route choice; once it fades, the policy recovers teacher_long's habits.
- l1k iteration 100: gap 2 m test 93% success, **100% through**, lap 7.36 s (teacher_long 4.7 s), cylinder crashes 3%; random hard
  only 9.4%. Strong BC (3.0) copies the tracker: threads, but is slow and fragile elsewhere. It keeps running (BC fades by 600).
- l1m (15:53, PID 9704), human demo starts. All 11 kept flights in the radio worktree's flights/ (skipping _discarded) were
  copied to runs/l1m/demos/gap_1.2_v0. All pass 6/6 gates; 5 end in success, 6 crash after the last gate while braking:
  20261218-150904_success, 152055_hit_ground, 152121_hit_ground, 152153_hit_ground, 152226_success, 152240_success,
  152320_success, 152401_hit_ground, 152420_success, 152449_out_of_bounds, 152609_hit_ground.
  Demo starts only use states with a gate ahead (DemoStarts); the BC samples are now also cut at the last gate (train.py), so
  the crashes after the course are never imitated. 9226 states, 74% within 1.5 s before a gap.
  Settings: route graft (runs/l1g/graft.pt), demo starts 25% of resets, human BC 0.05 fading to 0 at 300, no tracker, gap_share 0.3,
  route margin 0.5, k_xt 0.05, mid_start 0.2, 800 iterations, seed 3. Stop rule: under 5% through on the 2 m gap test at iteration 300.
  Risk: every flight is on one course (gap test variant 0). The per-variant check (scratch gapvar.py) compares variant 0 with 1-7.

## 2026-12-18 16:20 - l1k at 300, l1m at 100; with/without demo starts
- l1k iteration 300 (tracker BC now 1.5 and fading): random hard 23.4%, s/gate 1.39. Gap test per variant (512, seed 11), all widths:
  through 100% on variant 0 and on variants 1-7; success 83% / 97% / 98% at 1.2 / 2 / 3 m; lap 7.3-7.4 s (teacher_long 4.5-4.9 s).
  It copies the tracker: threads everywhere, but slow, and it crashes on random hard courses.
- l1m iteration 100 (human demo starts): random hard 62.4%. Gap test **without** demo starts (normal start): 0% through on variant 0
  and 0-0.05% on variants 1-7 (teacher_long: 0% / 0.05-0.09%). The 2 m gap lap is 4.49 s.
  **With** demo starts: new scripts/demo_start_eval.py flies 256 episodes from the recorded states. It goes through the gap the human
  was about to take in 48% (teacher_long 34%; many of these states are already committed to the gap). Later gaps: none.
  So far the demo starts teach only the last ~1 s before a gap, not the choice of line.

## 2026-12-18 16:15 - decision-window demo starts; l1m stopped early at 160, replaced by l1n
- Following the coordinator's suggestion: the route choice is made 2-6 m before the gate that comes before a pair, but 74% of
  l1m's demo-start states were within 1.5 s of the gap itself (after that choice). New demostarts.start_weights(decision_weight,
  base, before_m=8, before_s=1, after_s=0.3, pair_s=2) adds weight from 8 m (at most 1 s) before a gate that is followed by a gap
  within 2 s, to 0.3 s after that gate. A hand-built test checks it (window 80 steps before to 30 after the pass). 252 tests pass.
  On the owner's flights: about 1 s per window, 4 windows per flight.
- demo_start_eval.py decision mode: starts only in those windows; counts flights that go through a gap within 2.5 s.
  | policy | through the next pair from the decision window | success |
  |---|---|---|
  | teacher_long | 24.6% | 77% |
  | l1m iteration 100 | 43.4% | 84% |
  | l1k iteration 300 | 98.8% | 93% |
- l1m stopped at iteration ~165 (before its 300 check): its starts were weighted to the wrong moments and normal-start through was 0%.
- l1n (16:14, PID 11163): as l1m but demo starts 30% of resets with decision weight 8, gap weight 1, base 0.25 (most of the
  probability on the decision windows), no human BC, seed 4. Flights: the same 11 (no new ones at launch; list as for l1m).
  Stop rule: under 5% through (normal starts) on the 2 m gap test at iteration 300.

## 2026-12-18 16:30 - l1k at 400, l1n at 100
- l1k iteration 400 (tracker BC 1.0, fading): random hard 33.1%, s/gate 1.40; gap 2 m 98% success, 100% through, lap 7.39 s. Slowly
  recovering on random courses, still threading, not getting faster yet.
- l1n iteration 100: random hard 68.8%; gap 2 m from normal starts 0% through, lap 4.42 s; from the decision windows 33.6% through
  the next pair (teacher_long 24.6%, l1m at 100 43.4%), success 92%. Training demo episodes succeed 92%.

## 2026-12-18 17:00 - l1n stopped (rule); l1k at 600 takes the shortest route; l1o started
- l1n iteration 200/300: random hard 61.8% / 59.5%; gap 2 m through 0% / 0% from normal starts; from the decision windows 34.8%
  through the next pair (teacher_long 24.6%). Stopped at its rule (about iteration 305). Conclusion on human demo starts (11 flights,
  one course): they raise threading only when the policy is put into the human's state, and do not move the policy's own
  choice of line from a normal start, neither with gap-weighted (l1m) nor decision-window-weighted (l1n) starts.
- l1k iteration 600 (tracker BC has now faded to 0):
  - random hard 56.2%, s/gate 1.33 (teacher_long 87%, 0.88).
  - gap test per variant (512, seed 11): through 100% on variant 0 and on 1-7, at 1.2 / 2 / 3 m. Success 87 / 95 / 95%, lap 6.86-6.95 s
    (teacher_long 4.5-4.9 s; RoutePilot 8.3 s).
  - In distribution (gap_usage, 512 random hard courses): **through 77%** of gap pairs (teacher_long 0.2%). By width:
    85% / 86% / 82% / 80% / 71% / 55% at <1.5 / 1.5-2 / 2-3 / 3-4 / 4-6 / >6 m. **Flown/reference 1.033** (teacher_long 1.146).
    Success 54%, avg lap 9.1 s, fails: cylinder 161, box 62, gate 13 of 512.
  - From the decision windows of the human flights: 99.2% through.
  So l1k now flies the shortest route and threads gaps, but is slower per gate and crashes much more than teacher_long.
- l1k carries on to 800 (lr decay from 500, std to 0.1).
- l1o (16:58, PID 12933): continues l1k's iteration-600 weights without BC for 1500 iterations (lr decay from 1000), gap_share 0.15,
  seed 5, to see whether pure RL recovers speed and reliability while keeping the route. Stop rule: in-distribution through
  under 30% or gap test under 50% at any eval (going back to the old habit).

## 2026-12-18 17:55 - l1k finished; 2000-episode suite on l1k best (iteration 700); l1p started
- l1k iteration 800 (final): eval 72.9%, s/gate 1.18, gap 2 m 100% / 100% through, lap 6.03 s. best.pt = iteration 700 (78.4%).
- Suite (scripts/eval_suite_long.sh; results/shortest_path/l1k_it700_*.json), full difficulty, against teacher_long:
  | | teacher_long s11 / s12 | l1k it700 s11 / s12 |
  |---|---|---|
  | long-course success | 87.7 / 86.0% | 75.2 / 74.2% |
  | s per gate | 0.877 / 0.881 | 1.31 / 1.31 |
  | flown / reference (median) | 1.146 / 1.147 | 1.034 / 1.035 |
  | gap pairs gone through | 0.2 / 0.3% | 80.7 / 80.4% |
  | fails (cyl / box / gate, of 2000) | 77 / 44 / 118 | 296 / 165 / 33 |
  Through by width (s11): 89% <1.5 m, 87% 1.5-2, 84% 2-3, 83% 3-4, 75% 4-6, 65% >6 m (teacher_long 0-0.4%).
  24 gates (1000, seed 13): 33.6% success (teacher_long 60.5%), s/gate 1.36 (0.93), flown/ref 1.037 (1.165), through 56%.
  Gap test (2000 per width, seeds 11/12): success 97.8-99.6%, through 100.0% at every width, lap 6.50-6.64 s
  (teacher_long ~97%, 0.0%, 4.5-4.9 s). Two-gate course: not applicable (the route observation needs a long track).
- Verdict: l1k takes the shortest route (3.4% over the planner's route, against 15%) and threads gaps, but it flies slower
  (it covers the shorter route in more time) and crashes into obstacles twice as often. Not good enough to replace teacher_long yet.
- l1p (17:53): resume l1k best with the cross-track term off (k_xt 0), seed 6, 1500 iterations: does RL keep the gaps and find a
  faster, safer line without being held to the 0.5 m-margin route? Stop rule as l1o.
- l1o at iteration 300: eval 69.5%, s/gate 1.10, gap 2 m 97% / 100% through, lap 5.64 s: getting faster.

## 2026-12-18 18:35 - l1o at 1000 close to teacher_long's speed; l1p stopped
- l1o evals (1024 episodes, seed 777, full difficulty), iterations 500 / 600 / 700 / 800 / 900 / 1000:
  success 76.2 / 57.5 / 72.9 / 69.1 / 70.5 / 78.7%; s/gate 0.97 / 0.93 / 0.90 / 0.88 / 0.89 / 0.89 (teacher_long 0.88);
  gap 2 m: through 100% at every eval, lap 4.81 / 4.62 / 4.47 / 4.43 / 4.35 / 4.34 s (teacher_long 4.66 s going round).
  The lr and std anneal from 1000 to 1500.
- l1p (k_xt 0) iterations 400 / 500 / 600: 72.8 / 74.6 / 66.6%, s/gate 1.03 / 1.05 / 0.94, through 100%. Behind l1o at 600 (my rule),
  stopped at about 625. Without the cross-track term it still keeps the gaps; the term is not what holds the route.

## 2026-12-18 19:30 - l1o finished; 2000-episode suite; media/shortest_path
- l1o evals at iterations 1100 / 1200 / 1300 / 1400 / 1500: 81.3 / 76.4 / 80.8 / 75.4 / 80.3%, s/gate 0.86-0.90, gap 2 m 100% through,
  lap 4.19-4.33 s. best.pt = iteration 1100.
- Suite (results/shortest_path/l1o_best_*.json, l1o_it1500_*.json; 2000 episodes, seeds 11 / 12, full difficulty):
  | | teacher_long | l1o best (it 1100) | l1o it 1500 |
  |---|---|---|---|
  | long-course success | 87.7 / 86.0% | 79.9 / 79.8% | 79.3 / 78.4% |
  | s per gate | 0.877 / 0.881 | 0.892 / 0.897 | 0.893 / 0.898 |
  | avg lap | 6.41 / 6.47 s | 6.36 / 6.53 s | 6.37 / 6.51 s |
  | flown / shortest route (median) | 1.146 / 1.147 | 1.027 / 1.028 | 1.030 / 1.030 |
  | gap pairs gone through | 0.2 / 0.3% | 80.7 / 80.7% | 80.8 / 80.7% |
  | fails gate / cylinder / box (of 2000, s11) | 118 / 77 / 44 | 78 / 192 / 127 | 78 / 198 / 133 |
  | 24 gates, seed 13 (1000) | 60.5%, 0.93 s/gate, 1.165 | 44.9%, 0.927, 1.030 | 41.9%, 0.931, 1.033 |
  Through by width (best, s11): 89% <1.5 m, 87% 1.5-2, 84% 2-3, 83% 3-4, 75% 4-6, 65% >6 m (teacher_long 0-0.4%).
  Gap test (2000 per width, seeds 11 / 12): success 98.7-99.8%, through 100.0% at 1.2 / 1.5 / 2 / 3 m, lap 4.22-4.30 s
  (teacher_long ~97%, 0%, 4.5-4.9 s). No-obstacle control: 97% (it 1500: 88%), 3.66 s (teacher_long 86%, 3.66 s).
  Two-gate course: not applicable (the route observation needs a long track).
- Verdict: l1o flies the shortest route (2.7% over the planner's, against 14.6%) and threads 81% of gap pairs at the same speed
  per gate as teacher_long, but its success is about 7 points lower because obstacle crashes rose (319 vs 121 per 2000).
  Lap time is the same: the shorter path is flown closer to obstacles, not faster. Not copied to checkpoints/ (lower success).
- media/shortest_path/ (new folder; nothing overwritten), from l1o best:
  - 24_gates_hard.mp4: the same course and episode as media/3plus_gates/24_gates_hard.mp4 (seed 12345, teacher_long's
    median success, episode 17). The new policy crashes into an obstacle after gate 21 at 19.6 s (teacher_long finished in
    21.82 s, 368 m flown, shortest route 323 m). On those 100 courses: new 45% success, old 59%.
  - 24_gates_hard_top.png: top view, old flight vs new flight vs shortest route. The new flight follows the route through
    the gaps where the old one swings round the obstacles.
  - gap_2m.mp4: gap test variant 0, 2 m gaps, median success of 64: 4.27 s, through every pair.
  - 24_gates_hard_new_median.mp4: the new policy's own median success on the same 100 courses.
  Frames checked: HUD, FPV inset and top-view inset are correct; the gap flight goes between the poles.

## 2026-12-18 19:40 - safety fine-tune of l1o: l1q (wider route margin) vs l1r (more retries)
- Owner's choice: make l1o crash less while keeping the shortest-route line. Target: teacher_long's success (~87% random 3-12 gates,
  60% on 24 gates) with gap through >= 70% and flown/route <= 1.05. Stop rule: in-distribution through < 60%, or no gain in
  success after 600 iterations. No jobs were running on the Studio at launch (pgrep).
- Both resume l1o best (iteration 1100, runs/l1o/best.pt), 1200 iterations, lr and std anneal from 600 (final std 0.1), same
  physics and reward as l1o (gamma 0.998, r_crash 30, k_xt 0.05/0.75, mid_start 0.2, route_obs 6, gap_share 0.15):
  - l1q (PID 19196, seed 7): route margin ref_inflate 0.7 m (was 0.5; clearance from the drone's surface 0.53 m instead of 0.33 m),
    retry 0.5. Gaps narrower than 1.4 m between surfaces become "blocked" for the route.
  - l1r (PID 19197, seed 8): route margin unchanged (0.5), retry 0.8 (failed layouts re-flown more often).
  r_crash and speed untouched (AGENTS.md candidate fix 5). Physics as l1o (no wide thrust-to-weight / FOV noise), so the comparison
  with teacher_long and l1o stays like for like; the robustness requirement is a separate step.

## 2026-12-18 20:10 - l1q / l1r at iteration 300
- Training evals (1024, seed 777) at 100 / 200 / 300: l1q 79.0 / 79.0 / 78.8%, s/gate 0.835-0.851; l1r 78.8 / 74.3 / 78.4%,
  s/gate 0.86-0.88. Both keep 100% through on the 2 m gap test, lap 3.98-4.17 s. So far the policy spends the gains on speed
  (s/gate below teacher_long's 0.88) rather than on safety.
- gap_usage at iteration 300 (1024 random hard courses, seed 11): l1q 80.6% success, s/gate 0.851, flown/route 1.030, through 78.3%,
  obstacle crashes 136 (13.3% of flights; l1o best 16.0% at 2000 episodes); l1r 75.1%, 0.861, 1.027, 80.9%, 170.
  Neither is clearly above l1o yet (79.9% at seeds 11/12). Both continue; the anneal from 600 is the main lever left.
- Stop rule clarified (coordinator, 20:15): at iteration 600 stop only if in-distribution through < 60% or success < 72%; judge
  "no gain over l1o" at iteration 1000, after 400 iterations of anneal. l1r may be stopped at 600 if it is clearly behind l1q
  (worse success and more crashes), to give l1q the GPU.

## 2026-12-18 20:40 - iteration 600: l1r stopped (behind l1q), l1q continues into its anneal
- Training evals at 400 / 500 / 600: l1q 74.2 / 79.5 / 77.9%, s/gate 0.81-0.82; l1r 76.6 / 77.2 / 76.5%, s/gate 0.86-0.89. Gap test 2 m:
  both 97-100% success, through 99.9-100%.
- gap_usage at 600 (1024 random hard, seed 11):
  | | success | s/gate | flown/route | through | fails gate / cyl / box |
  |---|---|---|---|---|---|
  | l1q | 79.7% | 0.824 | 1.027 | 78.2% | 104 / 61 / 40 |
  | l1r | 74.4% | 0.876 | 1.027 | 80.1% | 109 / 90 / 63 |
  l1o best for comparison (2000, s11): 79.9%, 0.892, 1.027, 80.7%, per 1024 about 40 / 98 / 65.
- l1r is behind l1q on success and has more crashes: stopped at about iteration 610 (coordinator's rule). Checkpoints kept.
- l1q: obstacle crashes per flight fell by about a third against l1o (101 vs ~163 per 1024), but gate-frame crashes rose (104 vs ~40)
  and it flies faster (0.82 s per gate against 0.89). Success is level. Judged at iteration 1000 after 400 iterations of anneal.
- l1s (20:42, PID 21391, seed 9): l1q's set-up with an even wider route margin, ref_inflate 0.85 (0.68 m clearance from the drone's surface),
  from l1o best, 1200 iterations, anneal from 600. Since 0.5 -> 0.7 cut obstacle crashes by a third, this tests whether the trend
  continues. Gaps narrower than 1.7 m between surfaces become blocked for the route.

## 2026-12-18 21:15 - l1q at 1000: a gain over l1o; l1s at 300
- l1q training evals 700 / 800 / 900 / 1000: 76.4 / 77.8 / 78.1 / 82.1%, s/gate 0.80-0.81, gap 2 m 99-100% / 100% through, lap 3.76-3.89 s.
- gap_usage at 1000 (2000 random hard courses, seed 11; same setting as the l1o suite): **83.3% success** (l1o best 79.9%,
  teacher_long 87.7%), s/gate 0.800 (0.892, 0.877), flown/route 1.030, through 78.6%, fails gate / cyl / box 114 / 135 / 80
  (l1o 78 / 192 / 127). Passes the 1000 check (gain over l1o), continues to 1200.
- l1s (margin 0.85) at 100 / 200 / 300: 80.4 / 80.8 / 81.3%, s/gate 0.89 / 0.89 / 0.86, gap 2 m 100% through.

## 2026-12-18 21:30 - l1q finished
- l1q evals 1000 / 1100 / 1200: 82.1 / 80.5 / 84.5%, s/gate 0.80, gap 2 m 100% success and through, lap 3.69-3.76 s. best.pt =
  iteration 1200. Suite (scripts/eval_suite_long.sh, this Mac) started on runs/l1q/best.pt as l1q_it1200. l1s continues.

## 2026-12-18 21:40 - l1q suite: better than l1o, not yet teacher_long
- Suite on runs/l1q/best.pt (iteration 1200), this Mac, results/shortest_path/l1q_it1200_*.json:
  | | teacher_long | l1o best | **l1q** |
  |---|---|---|---|
  | long-course success s11 / s12 | 87.7 / 86.0% | 79.9 / 79.8% | **84.4 / 83.9%** |
  | s per gate | 0.877 / 0.881 | 0.892 / 0.897 | **0.800 / 0.805** |
  | avg lap | 6.41 / 6.47 s | 6.36 / 6.53 s | **5.78 / 5.88 s** |
  | flown / shortest route | 1.146 / 1.147 | 1.027 / 1.028 | 1.032 / 1.032 |
  | gap pairs flown through | 0.2 / 0.3% | 80.7 / 80.7% | 78.4 / 78.8% |
  | fails gate / cyl / box (s11, of 2000) | 118 / 77 / 44 | 78 / 192 / 127 | 81 / 143 / 85 |
  | 24 gates, seed 13 (1000): success, s/gate | 60.5%, 0.93 | 44.9%, 0.927 | **55.9%, 0.825** |
  Through by width (s11): 51% <1.5 m (l1o 89%), 87% 1.5-2, 83% 2-3, 82% 3-4, 75% 4-6, 64% >6 m.
  Gap test, 2000 per width, seeds 11 / 12: at 1.5 / 2 / 3 m success 99.2-99.9%, through 100%, lap 3.69-3.73 s
  (l1o 4.2-4.3 s, teacher_long 4.5-4.9 s). **At 1.2 m: through 0.0%, success 75.4 / 73.2%, 19-21% cylinder crashes,
  lap 4.58 s** (l1o: 100% through, 98.7%). The 0.7 m margin blocks gaps under 1.4 m in the route, so it goes round the
  1.2 m pairs, and on the gap test courses going round clips the poles. This is a regression on the narrowest gaps.
- Verdict: l1q beats l1o (+4.4 points success, 10% faster per gate, 24 gates +11 points) and is 9% faster than teacher_long per gate,
  but 3-4 points below teacher_long's success and below its 24-gate success. Not copied to checkpoints/.
- Media from l1q best into media/shortest_path_safe/ (new folder) started.

## 2026-12-18 21:55 - l1s stopped; adaptive route margin; l1t started
- l1s stopped at about iteration 700 (coordinator). Its 0.85 m margin blocks gaps under about 1.7 m between surfaces by design,
  the opposite of the owner's goal (the true shortest path). It was at 81.9 / 84.6% at 600 / 700 (training evals, seed 777),
  s/gate 0.86-0.87. Checkpoints kept in runs/l1s.
- Adaptive route margin (refpath.obstacle_margins, reference(inflate_min=...), TrackCfg.ref_inflate_min, carried by
  checkpoints and evaluate()): each obstacle is grown by m_i = clamp(min_j d_ij / 2 - 0.05, inflate_min, inflate), where d_ij is the
  plan-view surface distance to every other active obstacle (boxes by bounding circle). With 0.7 / 0.35: margin 0.7 where the
  nearest neighbour is 1.5 m or more away, 0.55 at a 1.2 m gap, 0.45 at 1.0 m; every gap of 0.8 m or more keeps a corridor.
  Gap test courses: route length 76.08 m (the straight one) at 1.0 / 1.2 / 1.5 / 2 m, where a fixed 0.7 m margin gave 79.15 /
  79.46 m (going round) at 1.0 and 1.2 m. Tests: a 1.2 m gap stays open (route = 12 m straight line, 0.75 m from each pole
  centre; the fixed margin goes round), a lone pole keeps 0.7-0.7196 m clearance (hand geometry). 254 tests pass.
- l1t (21:53, PID 24313, seed 10): from l1q best (iteration 1200), ref_inflate 0.7 with ref_inflate_min 0.35, 800 iterations, anneal
  from 400, otherwise as l1q. Stop rule: 1.2 m gap-test through < 80% at iteration 400, or random-course success < 82%.
  Target: 1.2 m threading >= 95% through and >= 95% success, keeping >= 84% random success and about 0.80 s per gate.
- media/shortest_path_safe/ from l1q best: 24_gates_hard.mp4 (the same course and episode: l1q crashes into a pole after
  108 m, around gate 8), 24_gates_hard_top.png, gap_2m.mp4 (3.68 s). Adding l1q's own median success on those 24-gate courses and
  a 1.2 m gap flight that shows the regression.

## 2026-12-18 23:05 - media/shortest_path_safe finished; dense obstacles (for l1u) built
- media/shortest_path_safe: added 24_gates_hard_new_median.mp4 (l1q median success, episode 60, 19.68 s) and gap_1.2m.mp4
  (goes round; 39% success in that 64-flight sample, 73-75% in the 2000-episode suite). README states the 1.2 m regression.
- Dense obstacle courses (owner's request, queued after l1t as l1u): TrackCfg.leg_cyl / leg_box (default 2 / 1, bit-identical:
  layouts, routes and 150 env steps compared against the previous commit). Same placement rules. Achieved per leg (legs after
  the first, difficulty 1, gap_share 0.15): default 2.90; 4/2 slots 5.31; **5/2 slots 5.98 (chosen)**; 6/2 slots 6.53.
  Window: per leg the nearest 2 cylinders and 1 box by plan-view surface distance (topk + sort + gather, no syncs), kept in slot
  order. check(): nearest 2 + 1 (as before) plus every obstacle of the previous, current and next leg. refpath, gaps.add_pairs and
  gap_usage (--track) handle any slot count. Tests: brute-force check on dense courses, clearance and count, masked reset,
  window hand geometry. 257 pass.

## 2026-12-18 22:20 - l1t passes its iteration-400 check
- l1t iteration 400 (runs/l1t/it400.pt): training eval (seed 777, 1024) 83.8%, 0.798 s per gate (300: 72.1%, a dip).
  Gap test 1.2 m, 1000 episodes, seed 11: **through 100%, success 97.8%**, cylinder crashes 1.7%, lap 3.71 s
  (l1q: 0% through, 75.4%; l1o: 100%, ~98.7%). Stop rule not met; it continues to 800 (anneal from 400).
- Dense courses, MPS (l1t running alongside, so rough): env step + policy at 4096 envs 15.9 ms dense (5/2) vs 22.3 ms default,
  i.e. no measurable cost from the full-leg check. Bank build (16384 layouts with routes) 102 s dense vs 9.5 s: l1u will
  renew the bank every 7200 steps instead of 2400.
- Window slot stability on dense courses (l1q flying, 512 envs, 151k env-steps within legs): 2.9 membership changes per leg,
  1 immediate flip-back (A->B->A) in total. Selection is kept per step, with no hysteresis needed.

## 2026-12-18 22:45 - l1t finished: meets its criteria
- l1t best = iteration 800 (training eval 89.5%, 0.778 s per gate). Suite (M4 Max, 2000 episodes, seeds 11 / 12; 24 gates 1000 at seed 13),
  results/shortest_path/l1t_it800_*:
  - random 3-12 gates: success 86.7 / 84.6%, 0.778 / 0.783 s per gate, flown/route 1.029, through 80.9 / 80.8%
    (by width: <1.5 m 89 / 87%, 1.5-2 m 87 / 88%, 2-3 m 84%, 3-4 m 83 / 81%, 4-6 m 75 / 77%, >6 m 66 / 65%); fails gate/cyl/box 78/101/82, 97/126/78
  - gap test 1.2 m: through 100%, success 98.7 / 99.3% (cylinder 1.1 / 0.6%), lap 3.64 s; 1.5-3 m: 100%, 99.6-99.9%, 3.61-3.63 s
  - 24 gates: 56.0%, 0.806 s per gate
  - against l1q: same random success (84.4 / 83.9), faster (0.80 -> 0.78), and the 1.2 m regression is gone. Against teacher_long
    (87.7 / 86.0%, 0.88 s per gate, 24 gates 60.5%): 1.0-1.4 points lower on random courses, 4.5 lower on 24 gates, 11% faster per gate.
  Not copied to checkpoints/ (coordinator: not now; success still below teacher_long).
- Mistake: the dense-course change to scripts/gap_usage.py shadowed a variable (L) and the suite's first seed-11 gap_usage crashed;
  fixed and rerun (the numbers above are from the fixed script).
- l1u started 22:47 from l1t best (dense courses: leg_cyl=5 leg_box=2, about 6 obstacles per leg; 4096 envs; gap_share 0.15,
  adaptive margin 0.7 / 0.35; bank_steps 7200; --max-rss-gb 44). Provisional --iters to measure s/it; will restart once sized to ~5 h.
- l1u sizing: 210 iterations at 4096 envs took 544 s (2.6 s/it including a 102 s dense bank build every 150 iterations and evals
  every 100). Training evals at 100 / 200 (dense courses): 34.7 / 43.7% (l1t starts at about 40% on dense courses).
  Sizing run stopped and its log kept as runs/l1u/train_sizing.log.
- l1u restarted 22:59 from l1t best (iteration 800): --iters 6500 --lr-decay-from 3900 (anneal over the last 40%), ETA about 03:50.
  Command: scratchpad l1u.sh = train.py --name l1u --resume runs/l1u/start.pt --envs 4096 --retry 0.5 --seed 11
  --track gap_share=0.15 ref_inflate=0.7 ref_inflate_min=0.35 leg_cyl=5 leg_box=2 --long --obst-enc --start-difficulty 1.0 --up 0.6
  --final-std 0.1 --lap-weight 0.1 --gap-eval 256 --max-rss-gb 44 --set gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75
  mid_start=0.2 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20 route_obs=6 route_step=2.5 bank_steps=7200.
  Watcher: scripts/dense_after.sh waits on its PID, then evaluates l1u / l1t / teacher_long on dense and normal hard courses
  (2000, seed 11, results/dense/), runs the gap test, and writes media/dense_obstacles (best 4 + median + top view).

## 2026-12-19 04:55 - l1u finished; dense evaluation and media
- l1u ran to 6500 (ended about 04:35). Training evals (dense, seed 777) rose from 35% to 81.2% at 6500 = best.pt. Peak memory rss 0.8 + gpu 8.3 GB.
- results/dense (2000, seed 11, M4 Max), dense = leg_cyl 5 leg_box 2:
  - l1u: dense 79.8%, 0.830 s per gate, flown/route 1.030, through 80%; normal 93.7%, 0.812 s per gate, through 81%
  - l1t (start): dense 28.1% (fails gate/cyl/box 78/909/450), 0.772; normal 86.7%
  - teacher_long: dense 17.5% (cyl 1192), 0.897, through 4%; normal 87.8%, 0.877
  - gap test l1u: 1.2-3 m through 100%, success 99.5-99.8%, lap 3.83-3.86 s. **Control course without obstacles: 77.4%
    (crash 18.6%, no cylinders), l1t 95.9%.** It has probably come to rely on obstacles; to be investigated.
  - The 93.7% on normal courses is a single seed. Run the multi-seed suite before any claim. Nothing copied to checkpoints/
    (coordinator's instruction).
- media/dense_obstacles (new folder): best_1..4.mp4 (256 dense 8-gate courses, seed 21, ranked by obstacle pairs flown between,
  then s/gate), median.mp4 (6.74 s), best_1_top.png, selection.txt, README.md. Frames checked.

## 2026-12-19 05:10 - l1u full suite; obstacle-free failures diagnosed (evaluation only, no training)
- Suite (M4 Max, results/shortest_path/l1u_it6500_*):
  - random 3-12 gates: success 93.7 / 93.05% (seeds 11 / 12), 0.812 / 0.815 s per gate, flown/route 1.029, through 81%
  - 24 gates (1000, seed 13): **79.8%**, 0.841 s per gate (teacher_long 60.5%, l1t 56.0%)
  - gap test 1.2-3 m: through 100%, success 99.45-99.85%; control without obstacles 77.4 / 78.9%
  - Coordinator's bar (24 gates > 60.5% and seeds 11/12 >= 87%) is met. Not copied to checkpoints/ (owner to decide).
- Obstacle-free diagnosis (scripts/empty_diag.py, 2000, seed 11, results/dense/empty_diag_s11.json); success rates:
  - gap-test control: l1u 77.4%, l1t 95.9%, teacher_long 83.0%
  - random hard, obstacles on: l1u 93.2%, l1t 85.4%, teacher_long 87.9%
  - same layouts with obstacles switched off: l1u 22.7%, l1t 65.9%, teacher_long 52.0%
  - So it is "no obstacles" in general, for every policy, and dense training made it much worse. l1u failures without obstacles:
    frame 963, missed 359, ground 220 (with obstacles: 80 / 0 / 6). Median speed at failure 17.8 vs 16.6 m/s, so not speed.
    Videos show dives under the opening and clipped top bars, i.e. height control.
  - Hypothesis (untested): obstacle features serve as a reference for line and height; difficulty-1 training almost never has
    empty legs. A possible fix (needs go-ahead) is a share of obstacle-free courses in training at every difficulty.
- media/dense_obstacles/empty_course_failures/: failure_1-3.mp4 + README (frames checked).

## 2026-12-19 08:45 - media/dense_calm (evaluation only)
- l1u best on dense courses (leg_cyl 5, leg_box 2, difficulty 1, seed 11, 512 episodes) with wind_max=0, gust_std=0 and push_prob=0:
  success 85.9% (fails gate/cyl/box 3/45/24), 0.825 s per gate. The same 512 under normal conditions: 76.8% (27/59/32/1).
- First success: episode 1 (episode 0 failed). 10 gates, 7.17 s, 123 m flown vs 120 m route, through 11 of 15 obstacle pairs crossed.
  Written to media/dense_calm/ (first_success.mp4, first_success_top.png, result.json, README.md); frames checked.

## 2026-12-19 09:55 - generator 2, numbered/LED gates, moving obstacles; l1v and l1w (worktree agent-acc6de1fcc22e4bfa)
- Branch started at main by mistake; fast-forwarded to long-courses, then merged worktree-agent-a59baf81121dc9d1a (conflicts only in
  .gitignore and LOG.md, both sides kept). Ported a28e's numbered seven-segment gate signs (render.py, CourseCfg.numbers, tests).
  Not merged: ae21 tilted gates / loops. t1a (its LOG and results/tilt_compare_t1a.txt there) reached 29% on the 30% tilted mix,
  0% on chimney/dive/stairwell/loop, and untilted success fell 86.8 -> 79.0%. A trained policy cannot fly them yet, and
  merging would change the check frames under every l1 checkpoint.
- Generator 2 (dronerl/coursegen.py, TrackCfg.gen=1): density class per course (none/sparse/normal/dense 15/25/30/30%, fill
  0/0.1/0.4/1.0 of 5 cyl + 2 box slots per leg, giving 0/~2/3.7/5.9 obstacles per leg); legs planned as straights (18-30 m),
  sweepers (20-70 deg), S-bends, hairpins (2 x 65-80 deg round an 8.5-10.5 m connector, with difficulty), turns both ways, with
  fallback to the original random legs where a plan does not fit; gate heights 1.0-5.5 m, flat / climb / dive legs (<= 25%
  slope); patterns on legs after the first: chicane (3 poles alternating sides), pole on the line, gap pair (gaps.add_pairs),
  scatter. Validation: refpath route on every leg and no obstacle in a gate's opening tube (gate_clear either way); 0 rejections
  in the samples so far. Bank of 16384 with routes on MPS: 97 s (old dense bank 92 s). Gate sizes NOT varied (1.52 m only):
  check, observation corners, renderer and refpath all use one gate_half.
- Defaults bit-identical: sha256 of obs/priv/rew over 150 steps (default courses, and l1u's dense config with route obs, l1u
  flying) equal for the previous commit and this code.
- Moving obstacles (TrackCfg.move_share, off by default; MovingTrackState with cyl_c/cyl_mv/box_c/box_mv): sinusoidal slide
  along a plan-view segment, 0.2-1.0 m/s peak, amplitude 0.5-2.5 m (why: module docstring). The swept segment keeps min_gap
  from every other swept segment, corridor_half + R from each gate's axis within move_keep = 3 m, the frame clearance, the start
  and other legs, and stays inside the arena. Track.check takes t0/dt and puts obstacles at their exact positions for every
  sweep sample. The route (route_obs, k_xt) is the snapshot made at episode start, never from future positions.
- Owner's change (via coordinator): no obstacle velocity for the actor. EnvCfg.priv_obst_vel adds body-frame obstacle
  velocities (18 columns) to the critic input only; ppo.graft_wider_inputs zero-initialises them (outputs unchanged, tested).
  Obstacle-history input for the actor is postponed until moving-tier results show it is needed.
- Renderer: LED strips (gate_glow: 0.2 m dashes on the frame front, self-lit; the next gate flashes at 3 Hz in videos, video
  leds=True); videos draw moving obstacles at their exact position per frame, and their sliding track on the map.
- Tests: tests/test_coursegen.py (11: density mix vs config, heights/turns/lengths, static clearances, independent flood-fill
  solvability on 18 dense/normal courses, validation rejects a blocked tube and a closed ring, moving obstacles keep every rule
  at 301 instants over 30 s, velocity = derivative, moving check vs a 2000-sample brute force, masked reset bit-identity, critic
  graft). 270 pass.
- Media: media/course_generator/contact_sheet.png (+ .txt), contact_sheet_moving.png (new folder).
- Physics for new runs: latency walk + jitter (--phys latency_walk=0.004 latency_jitter=0.002, owner's requirement; it cost
  earlier teachers nothing). Thrust-to-weight kept at the default spread (rand_kf/rand_mass, ~4.3-7.2): the wide 3-10 range
  degraded teachers before (AGENTS.md). Camera FOV does not apply to privileged teachers.
- l1v (Studio, PID 47533, started 09:48): from l1u best (runs/l1v/start.pt), generator 2 static mix, 4096 envs, 2400 iterations,
  anneal from 1400, --reset-std 0.2 --final-std 0.1, seed 21, l1u's route/reward settings; command in runs/l1v/cmd.sh. Launched
  from the uncommitted tree (git describe 1fd601d-dirty); the same code is commit 0ce1bc8 (runs/l1v/src holds the copy).
- l1w (M1 Max, ~/drone-ai-remote/l1w): as l1v, seed 22, plus moving share 0 -> 0.3 from iteration 300 over 300 (picked up at
  bank renewals, every 150 iterations).
- Stop rule (both): random hard courses (old sampler) < 90% or gap use < 70%. Comparison machine: M1 Pro (gen_suite.py, l1u
  baseline running there now).

## 2026-12-19 11:50 - l1v finished: fails the stop rule on old courses; l1x started (mix with the original sampler)
- l1v ended 11:37 (2400 iterations, ~6300 s of training plus bank builds). Training eval (gen-2 mix, seed 777): 78.4% at 100, dip to
  64-72% while std was 0.2 (500-1200), then 82.7% at 2400 = best.pt, 0.825 s per gate, gap-2 m test 100% through.
- Quick check on the Studio (decision only, not for comparison): old random hard courses, 2000, seed 11: 85.5% (l1u 93.7%),
  gap use 80.7%, fails 108 frame / 110 cylinder / 67 box. Below the 90% stop rule. Full suite queued on the M1 Pro (results/gen/l1v.json there).
- l1u baseline suite on the M1 Pro (comparison machine), results/gen/l1u.json: old hard 93.7 / 93.05%, 24 gates 80.1%, dense 79.95%,
  empty 22.3%, gen-2 mix 65.6 / 62.9%, moving tier 38.4 / 33.4%, gaps 1.2-3 m 99.5-99.7% success, 100% through. (Studio's numbers for old
  hard / 24 gates / dense were 93.7 / 79.8 / 79.8: the machines agree.)
- New TrackCfg.old_share: a share of every generator-2 batch comes from the original sampler (same slots, gap_share, motion), validated
  alike (test added).
- l1x (Studio, PID 51974, 11:48): from l1v best, gen-2 mix with old_share 0.4 (original dense sampler, gap_share 0.15, as l1u trained),
  1600 iterations, anneal from 600, reset-std 0.15 -> final 0.1, seed 23; otherwise as l1v (runs/l1x/cmd.sh). Aim: keep l1v's gen-2
  gains and recover >= 90% on old courses.

## 2026-12-19 12:20 - loaned M1 Max (Daniels-Macbook-2022): l1y
- Setup (~/drone-ai-remote only): CPython 3.12.11 copied from this Mac, `python -m venv --without-pip`, then only the packages
  training needs copied from this Mac's venv (torch, numpy, psutil, sympy, mpmath, networkx, filelock, jinja2, markupsafe,
  fsspec, typing_extensions; no uv cache). Footprint 764 MB; free disk 3.6 GB before (owner since freed space: 7.0 GB).
  Expected end footprint ~1 GB (24 checkpoints of 8.6 MB). torch 2.15.0, MPS works.
- train.py --save-every N keeps runs/NAME/ckpt_<iter>.pt (separate files), --eval-episodes; end-to-end CPU test (resume from a ckpt).
- l1y (PID 90919 there, ~12:15): from l1v best; gen-2 mix with old_share 0.4 (as l1x) plus the moving tier (share 0 -> 0.3 from
  iteration 200 over 300); 2400 iterations, anneal from 1400, --save-every 100, seed 24, --max-rss-gb 40; runs/l1y/cmd.sh there.
  Copy-back: runs/l1y/sync.sh on the Studio rsyncs ckpt_*, best, last, metrics.jsonl, train.log every 15 min (log in runs/l1y/sync.log).
- Rationale: l1w (moving, no old-course mix) will likely lose old courses as l1v did; l1y is the moving-tier run with the mix.

## 2026-12-19 13:15 - l1v suite; l1x finished and passes the old-course rule; l1z started
- l1v suite (M1 Pro, 2000 episodes; 24 gates 1000), against l1u on the same machine:
  old hard 85.65 / 85.35% (l1u 93.7 / 93.05), 24 gates 56.5% (80.1), dense 57.5% (80.0), **empty 93.1% (22.3)**, gen-2 mix 82.3 / 82.9%
  (65.6 / 62.9), moving tier 51.8 / 50.2% (38.4 / 33.4), gap test 1.2 m 97.75% success 100% through (99.5). l1v fixed empty courses and
  learnt the new mix, at a large cost on dense and old courses. Fails the stop rule (old hard < 90%).
- l1x ended 12:57 (1600 iterations, best = 1600, training eval on its 40% old / 60% gen-2 mix 78.8%, still rising). Studio quick check
  (seed 11, 2000): old hard 90.2%, gap use 80.8% -> passes the stop rule, barely. Full suite queued on the M1 Pro (results/gen/l1x.json).
- l1z (Studio, PID 56251, 13:05): from l1x best, old_share 0.5, 2000 iterations, anneal from 800, reset-std 0.12, --save-every 100, seed 25
  (runs/l1z/cmd.sh). Aim: more consolidation on both distributions.

## 2026-12-19 13:20 - moving tier needs a live route; l1w stopped; HANDOFF NOTES (this agent stops here)
- Coordinator's finding (main repo media/owner_course_s45270/README.md; scripts in the scratchpad owner_course/): on the owner's gen-2
  moving course (seed 45270) l1u, l1v, l1x and l1y (it200/300) all hit the same moving pole after gate 4 (0% of 200 calm episodes);
  teacher_long (no route input) 88.5%. The route input (route_obs, k_xt) is the snapshot made at episode start; pole 20 is 0.70 m from
  it at t=0 but 0.02 m at t~3.4 s, and the policies trust the route. With obstacles frozen, l1u and l1x succeed.
- **The moving tier needs a live route**: re-plan the route from CURRENT obstacle positions in flight (every 10-20 control steps,
  current + next leg only), never from future positions or velocities. Not implemented yet.
- l1w stopped at ~iteration 1900 (13:18) for this flaw; checkpoints kept on the M1 Max (~/drone-ai-remote/l1w/runs/l1w: best.pt,
  last.pt, last_at_stop.pt) and copied to runs/l1w here (no src). Training evals: see runs/l1w/train.log (18 EVAL lines).

### State of every run (13:20)
- l1v (done, Studio): runs/l1v/best.pt (it 2400). Suite (M1 Pro) results/gen/l1v.json on the M1 Pro (~/drone-ai-remote/evalgen):
  fails the stop rule (old hard 85.65 / 85.35%). Fixed empty courses (93.1%).
- l1x (done, Studio): runs/l1x/best.pt (it 1600). Studio quick checks: old hard s11 90.2%, gap use 80.8%, dense 70.9%. M1 Pro suite
  running (results/gen/l1x.json / l1x.log there): so far old hard 90.0 / 91.55%, 24 gates 68.6%. Passes the stop rule (barely).
- l1z (RUNNING, Studio, PID 56251, from l1x best, old_share 0.5, 2000 iterations, --save-every 100, ~1 h, ends ~14:15):
  runs/l1z/. Watcher not owned by anyone after this agent stops: check `ps -p 56251`. Static mix only, so the route flaw does not
  apply. Next: gen_suite on the M1 Pro (scp best.pt to ~/drone-ai-remote/evalgen/runs/l1z/, then
  `scripts/gen_suite.py runs/l1z/best.pt --out results/gen/l1z.json`).
- l1w (STOPPED, M1 Max): see above. M1 Max now idle.
- l1y (RUNNING, loaned Daniels-Macbook-2022, PID 90919, ~/drone-ai-remote/l1y, from l1v best, old_share 0.4 + moving 0->0.3, 2400
  iterations, ckpt every 100, ends ~15:30): has the same snapshot-route flaw. Left running only until a replanning run can replace
  it; stop it then (`ssh charlesrollston@Daniels-Macbook-2022.local pkill -f "name l1y"`). Copy-back watcher runs/l1y/sync.sh
  (Studio, every 15 min, exits when l1y ends; log runs/l1y/sync.log). Disk there: keep >= 4 GB free, footprint <= 2 GB (now ~0.8 GB).
- M1 Pro (~/drone-ai-remote/evalgen): comparison machine; results/gen/{l1u,l1v,l1x}.json there (copy them back into results/gen/).

### Done in this worktree (branch worktree-agent-acc6de1fcc22e4bfa)
- Merges: long-courses + gap branch a59b; a28e numbered gates ported. ae21 tilt/loops NOT merged (reasons above).
- dronerl/coursegen.py generator 2 (TrackCfg.gen=1, old_share), moving obstacles (MovingTrackState, add_motion, Track.advance, exact
  moving check), critic-only obstacle velocity (EnvCfg.priv_obst_vel + ppo.graft_wider_inputs), LED gates (render gate_glow, video
  leds), videos of moving courses, train.py --move-from/--move-share/--move-ramp/--save-every/--eval-episodes, scripts/course_sheet.py,
  gen_suite.py, moving_media.py (tested on l1u, 24 courses; frames checked). tests: test_coursegen.py (13), test_train_script.py. 
  Defaults bit-identical (hash check). Contact sheets in media/course_generator/.

### Not done
- Live route replanning for moving courses (see above; also a test that the route never passes within the margin of an obstacle's
  current position, allowing for the replan interval; measure throughput; refpath.reference is NOT sync-free (torch.where(m), chunk
  loop), so it needs a fixed-shape variant or a CPU-side replan with care for MPS rules).
- Then: restart the moving tier (from l1z or l1x best, old_share 0.4-0.5 + move ramp + replanning) on the loaned Mac or M1 Max; re-run
  the owner-course check (scratchpad owner_course scripts) on it.
- media/moving_obstacles/ (scripts/moving_media.py CKPT --out media/moving_obstacles) from the chosen run; README with numbers.
- Final comparison table against l1u on all suites (gen_suite), REPORT/README updates. Nothing copied to checkpoints/.
- Next stage from the owner (tilted gates, power loops, split-S, horizontal last): not started. LED glow and gate numbers are per
  gate SLOT; repeated gates need per-visit numbering and glow following the visit index.

## 2026-12-19 14:15 - live route replanning (new agent); owner-course check; l1aa, l1ab launched
- Took over from the 13:20 handoff. Implemented the live route for moving obstacles (commit c91a0b0):
  `refpath.leg_routes(st, rows, legs, ...)` re-plans one leg per row from the obstacles' CURRENT positions (never velocities or
  future positions). Same problem as `reference()` (portal=1, reach=0, same adaptive margins, polygons and height rule), but
  fixed-shape and sync-free: tangent edges only (2 tangent corners per polygon, polygon neighbours, target), edges blocked by the
  exact grown shapes (disc r+margin, box grown with round corners) instead of the circumscribed polygons, Bellman-Ford over the
  edge list for K-1 = 23 rounds (real routes need <= 16 segments, measured on 15k moving legs), predecessors from tight edges.
  `Track.replan` rewrites only legs that have a moving obstacle; `EnvCfg.route_replan` (N steps; env i re-plans at ticks t = i mod N,
  current + next leg, after resets, before observe) and `route_replan_cap` (share of those legs per step, moving legs first via a
  fixed-size topk). Default 0 = off, bit-identical. Checkpoints trained with it carry route_replan in env_overrides.
- Agreement with reference() on static courses (512 dense gen-2 + 512 old-sampler courses, ~11.6k legs): all found, length
  equal to 2e-5, every route point within 2 cm (the polygons' corners).
- Cost (Studio MPS, shared with l1z): leg_routes ~55 ms per call for 820 legs of dense 5+2-slot courses (~12 ms on 2+1-slot
  courses). Env step at 4096 envs, gen mix with move_share 0.3: 25.9 ms without; replan 10 = 105.7 ms; replan 10 cap 0.5 = 58.1 ms;
  replan 20 cap 0.5 = 41.4 ms (+60 % env-only). Most of it is the edge clearance tests (boxes ~23 ms, discs ~9 ms per call).
- Tests: tests/test_replan.py (8): closed-form single pole, random scenes vs the grid Dijkstra of test_refpath, brute-force numpy
  clearance of replanned routes on moving courses at 3 times (>= margin - 2 mm), env in flight: routes clear current obstacles by
  margin - peak speed x interval (and the same bound FAILS without replanning), static courses: same route as reference() and env
  bit-identical with replanning on, masked reset / replan rows leave other envs identical. test_refpath/coursegen/track/env pass (64).
- Side finding (not fixed): Track(TrackCfg(gen=0, move_share>0)) crashes in Track.sample (TrackState gets cyl_c); no recipe uses
  the original sampler with moving obstacles directly (old_share goes through coursegen).
- **Owner course s45270 with replanning** (calm, 200 eps, seed 11, Studio CPU; scratchpad replan/eval_owner_replan.py with this
  branch's dronerl + the radio branch's flights/courses/demostarts):
  | policy | no replan | replan 10 | replan 20 | deterministic (replan 10) |
  | l1u best | 0 % | **99.0 %** (avg 9.08 s, best 8.34) | 99.0 % | success 8.85 s |
  | l1x best | 0 % | 67.5 % (avg 8.61, best 7.86) | 66.5 % | success 8.46 s |
  teacher_long (no route input) 88.5 % / 9.96 s for reference. l1x's remaining failures are all HIT_CYLINDER on pole 20 after gate
  4: the replanned route clears the pole by its 0.67 m margin, but l1x flies 0.5-0.6 m off it toward the pole (inside xt_free 0.75)
  at ~25 m/s. A policy habit, not a route fault; expected to go with moving-tier training.
- l1x gen_suite (M1 Pro) finished: old hard 90.0 / 91.55 %, 24 gates 68.6 %, dense 71.2 %, empty 92.6 %, gen2 85.9 / 85.2 %, moving
  54.0 / 51.2 % (no replanning), gaps all >= 98.9 %. results/gen/{l1u,l1v,l1x}.json copied back. M1 Pro code updated to c91a0b0+;
  running the moving tier with --replan 20 for l1x, l1u, l1v (results/gen/*_replan20.json there).
- **l1aa** (loaned Daniels-Macbook-2022, ~14:00, ~/drone-ai-remote/l1aa, runs/l1aa/cmd.sh): from l1x best, old_share 0.45 + moving share
  0 -> 0.3 from iteration 50 over 300, route_replan=20 route_replan_cap=0.5, 1600 iterations, anneal from 900, seed 26, otherwise
  the l1y recipe. Copy-back: runs/l1aa/sync.sh (every 15 min).
- **l1ab** (M1 Max Noahs-MacBook-Pro, ~14:15, ~/drone-ai-remote/l1ab): same recipe, seed 27 (second seed). runs/l1ab/sync.sh.
- Plan: l1y to be stopped once l1aa trains normally; l1z (Studio) ends ~15:05 -> its gen_suite on the M1 Pro, and if it beats l1x
  a third moving run from l1z best (l1ac). l1z ends later than the handoff estimate (3.4 s/it).

## 2026-12-19 14:45 - replanner 2x faster; M1 i64-atomic crash caught; l1aa/l1ab restarted; l1y stopped
- l1y STOPPED 14:17 at ~iteration 745 (snapshot-route flaw; replaced by l1aa). Checkpoints kept there and copied here: runs/l1y
  (best, last, last_at_stop, ckpt_00100..00700).
- **Mistake caught**: the M1 Pro moving-tier suite crashed in leg_routes: "Unsupported i64 atomic operation" (int64 scatter_reduce
  for the predecessors; M1/M2 GPUs have no 64-bit atomics; the M4 Max does). l1aa (loaned) and l1ab (M1 Max) would have crashed at
  the first moving bank (~iteration 150). Fixed with a float32 scatter (indices exact); checked on the M1 Pro GPU (MPS vs CPU on the
  same 3823 moving legs: identical lengths to 2e-6; one leg picks the other side of an equal-length detour).
- Speed-up (commit c4f41aa): only candidate edges are clearance-tested: an edge leaving a corner must keep that corner's polygon on
  one side (a shortest path bends round its own polygon). Dense 5+2-slot legs have <= 747 such candidates of 1938 (measured on
  ~15k moving legs); `edges=800` keeps them all (path diff 0.0 vs unpruned) at half the cost (820 legs: 67 -> 35 ms).
  Env step, 4096 envs, gen mix, move_share 0.3 (Studio, shared GPU): no replan 20.5 ms; replan 10 = 57.9 ms; replan 10 cap 0.5
  = 42.9 ms; replan 20 cap 0.5 = 37.0 ms.
- l1aa and l1ab RESTARTED ~14:35 from scratch with commit c4f41aa (same cmd.sh; they had reached ~iteration 70, no moving bank yet).
  Their metrics.jsonl still holds the aborted first ~80 lines (a remote zsh glob failed, so the rm did not run): the new run's lines
  start again at "it": 1. Old logs: runs/<run>/train_aborted_i64.log there.
- Lesson: the remote login shells are zsh; an unmatched glob (`rm -f x/*.pt`) aborts the whole command there. Use bash -c or
  setopt nonomatch for remote cleanups.
- M1 Pro: code updated to c4f41aa; moving tier with --replan 20 for l1x, l1u, l1v restarted (results/gen/*_replan20.json).
- Watchers: runs/l1aa/sync.sh, runs/l1ab/sync.sh (copy-back every 15 min); runs/l1z/after_l1z.sh (waits for l1z PID 56251, then
  gen_suite l1z on the M1 Pro after the replan suites, copies results/gen back).
- 14:30: l1y no longer running on the loaned Mac (last log line iteration 740, std 0.35, moving share 0.3; not stopped by this
  agent). Final copy-back done by runs/l1y/sync.sh (checkpoints ckpt_*.pt, last/best, metrics, train.log in runs/l1y).

## 2026-12-18 11:30 - camera student with memory (MemStudent), run s2d started (worktree agent-a28e3b679957f2a59)
- Per-env camera: `Renderer.set_fov` (per-env focal length) and per-env tilt in `fpv_camera_pose`; `Sensors(fov=, tilt=, cam_noise=)` draws
  them per episode and gives the net the believed values (true + calibration noise). Off by default; checkpoints/student.pt evaluates
  byte-identically (300 episodes, seed 11, old vs new code).
- Memory: `Sensors(memory=True)` keeps one frame per second in a per-env ring buffer (11 slots, uint8; 11 not 10 so the "10 s" frame,
  9.5-10.5 s old, is always still there), cleared only at episode reset. `MemStudent` = old CNN + GRU, plus the cached CNN features of
  the frames closest to 2, 3, 4, 5 and 10 s ago, each with its exact age, pooled by one attention step with a learned null token and
  explicit missing flags. Remembered features come from the CNN pass the newest frame gets anyway: no extra CNN work per step.
  Extra aux targets: gate after next, nearest obstacle vector and clearance. `graft()` starts it from student.pt with zero weights on all
  new inputs (tested: identical actions).
- Inference (per 10 ms control step, CNN every other step), M4 Max CPU 1 thread batch 1: old 0.36 ms, new 0.43 ms (CNN 0.71 ms per frame,
  rest 0.08 ms). 4 threads: 0.26 / 0.31 ms. MPS batch 1: 1.05 / 1.48 ms (launch overhead); MPS batch 1024: 11.8 / 14.0 ms (GPU shared
  with two PPO runs during the measurement).
- Cheaper CNN, measured not guessed: same frames (20k train / 10k validation, FOV 90-110, two-gate + long), 4000 steps each, predicting
  the aux targets from one frame. Validation MSE: base 0.112, slim (16-32-48-64 ch) 0.120 (+7%), depthwise-separable 0.121 (+8%), base
  initialised from student.pt 0.104. CPU batch-1 frame time: base 0.71 ms, slim 0.48 ms, depthwise 1.78 ms (slower: PyTorch CPU depthwise
  kernels). Decision: keep the base CNN (most accurate, can be grafted); slim would save only ~0.1 ms per step.
- teacher_long.pt is poor on the two-gate course (36.6% success, 2000 episodes seed 11) and teacher_vision on long courses (2.2%), so
  distillation now runs two env groups with their own teachers (`--long-share 0.5 --long-teacher`).
- Teachers under the new physics options (2000 two-gate / 1000 long episodes, seed 11): latency walk 4 ms + jitter 2 ms: 95.5% / 86.0%
  (unchanged). tw_range 4-8: 91.5% / 76.9%. tw_range 3-10: 79.1% / 55.1%. Teacher labels on 3:1 and 10:1 airframes would be poor until the
  teachers are retrained, so s2d uses 4-8.
- Speed: long-course frames cost 462 ms per 512 envs against 15 ms on the two-gate course (all 12 gates, 24 cylinders and 12 boxes
  are traced). `Sensors(window=True)` draws only gates next-1..next+2 and the obstacles of those legs: 131 vs 641 ms (tested equal to a
  full render with the far objects removed). The training unroll now batches everything that does not depend on h; the CNN backward
  is then the main cost (293 of 524 ms per 64-env chunk).
- Mistake: first s2d launch (2 epochs, full long-course rendering) ran at 36 s per iteration (~20 h). Stopped after 20 iterations
  (kept as runs/s2d_aborted in the worktree) and relaunched with the two speed-ups and 1 epoch.
- s2d: `distill.py --arch mem --graft checkpoints/student.pt --teacher checkpoints/teacher_vision.pt --long --long-share 0.5
  --long-teacher checkpoints/teacher_long.pt --window --envs 1024 --horizon 100 --chunks 16 --epochs 1 --iters 1500 --lr 2.5e-4 --warm 100
  --eval-every 150 --eval-episodes 256 --fov 90 110 --tilt 42 48 --cam-noise 2 1 --phys latency_walk=0.004 latency_jitter=0.002 tw_range=4,8`.
  ~18 s per iteration while two PPO runs share the GPU, ~24 GB (driver 22.8 GB), ETA about 20:00. 205 tests pass.

## 2026-12-18 12:00 - numbered gates and a gate counter for the student (owner request); s2e queued after s2d
- Renderer: `CourseCfg.numbers` (also on TrackCfg) puts the gate's number (1-99, seven-segment bars) on a sign above it, and colours
  the gate rainbow by (number-1) % 7, so neighbours differ in colour beyond the range where digits can be read. Off by default
  (all earlier render tests unchanged). Windowed long-course frames pass each gate's own number (test fails without it).
- Legibility at 96 px, 100 deg FOV (media/numbered_gates/legibility/sheet_x4.png, rows 2, 3, 5, 7, 10, 20 m; gates 3, 7, 12, 24):
  2-5 m clearly readable; 7 m single digits readable, two digits marginal; 10 m not readable (blobs); 20 m colour only.
  So digits help near a gate (about 7 m, ~0.3 s at race speed) and colour carries the identity further out.
- CountStudent: MemStudent + explicit counter k (embedding of k, "last gate" and "finished" flags) given to the GRU as a rule.
  Pass head (BCE: a pass event in the last 0.1 s) and read head (which gate is the target, 25 classes). GateCounter at run time:
  k += 1 when the pass head fires, then 0.25 s refractory; correction: if the read head names k+1 or k-1 with p > 0.9 for 10 steps
  in a row, k is set to it. Inference cost, CPU 1 thread batch 1, per 10 ms step: 0.52 ms vs MemStudent 0.46 ms (same session).
- distill.py --arch count: scheduled sampling of the counter (share of episodes flown on the student's own counter rises 0 -> 0.8
  over 300 iterations), 5% of episodes get a one-gate counter error at 0.5-5 s, labels from the true count. compare_students.py
  reports counter accuracy, injection recovery, and true-counter / no-correction / no-numbers cases.
- Rendering cost: numbered long-course frames ~295 ms per 512 envs (windowed, compiled, GPU shared) vs 131 ms without numbers.
- Context: the old student under s2d's randomisation (500 two-gate episodes, seed 11): nominal 79.2%, FOV 90-110 + tilt 42-48 58.8%,
  T/W 4-8 + latency walk 71.2%, all together 56.6%. s2d's training figures (two-gate ~32% at iteration 130, on its own control and the
  training mix) are below that so far.
- s2e queued: `scripts/after.sh 81630 ... distill.py --name s2e --arch count --init-mem runs/s2d/best.pt --numbers` with s2d's other
  settings, 600 iterations, --own-to 0.8 --own-iters 300 --inject 0.05. Log runs/s2e/train.log in this worktree. 212 tests pass.

## 2026-12-18 13:52 - s2e moved to the second machine (M1 Max), started from student.pt; local s2e queue cancelled
- Machine: `charles@Noahs-MacBook-Pro.local` (Apple M1 Max 32-core GPU, 64 GB), everything in ~/drone-ai-remote/student (git archive of
  this branch at dfe5674; code and the three checkpoints verified identical by md5). PID 18770 (python; caffeinate 18772 is its child).
  Log ~/drone-ai-remote/student/runs/s2e/train.log; to be copied back into runs/s2e here when it ends.
- Start point: s2d's best so far (iteration 150) is worse than student.pt on the two-gate course (43.8% vs ~57% for student.pt under the
  same randomisation; s2d at 300: 39.5% two-gate, 3.9% long). So s2e starts from student.pt (`--arch count --graft checkpoints/student.pt`)
  like s2d did, which also makes s2e vs s2d a clean comparison of numbered gates + counter (same start, same settings). The local after.sh
  queue (PID 86072, s2e from s2d's best) was killed before it started.
- Settings as s2d plus `--numbers --own-from 0 --own-to 0.8 --own-iters 300 --inject 0.05`, 1000 iterations, warm 100.
- 28.5 s per iteration on the idle M1 Max (~1.6x slower than s2d on the shared M4 Max), ~25 GB (GPU 24.8 GB), 68% memory free there.
  ETA ~22:15 AEDT. At iteration 20 the own counter was right on 91.8% of judged steps (few episodes use it yet), pass loss 0.041.
- Machines are statistically but not bitwise equal (teacher_long 86.5% vs 86.7%), so the final s2e / s2d / student.pt comparison will be
  run on one machine.

## 2026-12-18 14:20 - s2d stopped by the coordinator (owner's decision) at iteration ~475
- Reasons (from the main checkout's LOG): trailed student.pt, distils teacher_long (which never threads gaps), and held ~24 GB of the GPU.
  runs/s2d/best.pt (iteration 450, saved 14:10) and last.pt are kept. Selection evals (256 episodes, seed 777, randomised camera):
  it 150 two-gate 43.8% / long 0.8%; it 300 39.5% / 3.9%; it 450 45.3% / 3.1%. For comparison, student.pt under the same camera and
  physics randomisation: ~57% two-gate (500 episodes, seed 11), 0% long.
- New rule: the next student is distilled only from a teacher that passes the gap test (l1g/l1h in progress).
- s2e (M1 Max) continues: iteration 80, own-counter share 0.21, own counter right on 98.7% of judged steps, pass loss 0.013, read loss 0.013.

## 2026-12-19 00:00 - s2e finished; comparison with student.pt and s2d (all on the M1 Max)
- s2e ended ~21:00 on the M1 Max (1000 iterations, ~7.3 h). runs/s2e copied back here (best.pt = iteration 900, 20:17; last.pt 21:00).
  In-loop eval at the end: two-gate 54.3%, long 3.5% (256 episodes, seed 777, random lens).
- Comparison: `scripts/cmp_s2e.sh` -> results/s2e_compare.jsonl, all on the M1 Max, 2000 episodes per row, seeds 11 and 12 (long-course
  ablations seed 11 only), full difficulty, nominal physics. s2e on numbered gates, windowed long frames; student.pt and s2d on plain gates.
  s2d is its best.pt from iteration 450 (stopped early, so it had less than half of s2e's training).

  | | student.pt | s2d (450 it) | s2e (900 it) |
  |---|---|---|---|
  | two-gate, nominal lens | **78.6%** | 51.7% | 61.2% |
  | two-gate, FOV 90-110 + tilt 42-48 | 59.5% | 48.5% | 58.3% |
  | two-gate, latency 50 ms | **59.5%** | - | 48.3% |
  | long 3-12 gates: success | 0.0% | 2.8% | **4.8%** |
  | long: chance per gate | 45.5% | 62.5% | **66.8%** |
  | long: missed gates (share of flights) | 55% | 11% | 10% |

- Counter (s2e): detector fires match true passes (two-gate 6018 vs 6027, long 7654 vs 7649); the counter is right for the whole flight in
  99.8% (two-gate) / 99.2% (long) of flights; read head right on 99.9% / 99.8% of steps. The simulator's true count instead of the own
  counter gives the same success (61.0%, 5.1%), so the counter is not what limits the student.
- The policy depends on the counter: frozen at 0 (detector off) success drops to 32.5% two-gate and 0.8% long.
- Injected one-gate errors (every flight, at 0.5-4 s): correction rule on recovers 93% (two-gate) / 87% (long) of counters, off 47% / 11%;
  success 60.7% vs 58.5% and 5.2% vs 3.2%. Without injected errors the rule never changed anything (identical results with it off).
- Without numbers on the gates (same layouts) s2e falls to 33.6% / 1.9%, although its counter stays 98-99% right: the CNN now relies on the
  numbered/coloured look of the gates. This is not a clean "numbers help" test; that needs a twin run without numbers of equal length.
- Old frames blanked: no change (61.0% vs 61.2%, long 4.9% vs 4.8%): the network does not use the 2-10 s memory yet.
- Why long courses are so low: success falls as the per-gate rate to the power of the gate count (0.668^7.4 = 5%). Failures are gate frames
  57%, cylinders 23%, boxes 9%, missed gates 11%. teacher_long's gap avoidance is not the cause: the teacher itself succeeds 86% with that
  habit (77% under the T/W 4-8 used here), and copying a detour does not crash. The student is simply not precise enough per gate.
- Verdict: the gate counter works as designed (accurate, used, recoverable) and the student beats student.pt on long courses (per-gate
  67% vs 46%, misses 10% vs 55%), but it is clearly worse than student.pt on the plain two-gate course (61% vs 79%) and at 50 ms latency.
  Not copied to checkpoints/. Per the new rule, the next student should be distilled from a teacher that passes the gap test.

## 2026-12-19 afternoon - gate pairs and decoys (worktree agent-ae1c7d9cb278c47df); l1ad launched
- Merged: acc6 (generator 2, moving obstacles, replanning, LED gates), a5aa (camera student, orange numbered gates, LED flash toggle),
  a28e (CountStudent). Full suite 300 passed after the merge; 326 with the new tests.
- New: `Reason.WRONG_GATE` (8): flying through any gate but the next one (same pass geometry) ends the flight as a miss with the crash
  penalty. Only in crossover mode (`CourseCfg.wrong_gate`, switched on by Track when pairs/decoys are on). The old "behind" miss stays; only
  the loop back from a gate to its partner is exempt, and crossover mode adds a per-gate time limit (`EnvCfg.cross_gate_time` 5 s).
  Regression test: skirting the true next gate at 2 m and 5 m without crossing is MISSED_GATE (old reward-hack lesson).
- `dronerl/companions.py`: crossover pairs (a later gate beside an earlier one, from gate 3; `pair_next` share are the very next gate)
  and decoys (extra columns, wrong number, never in the sequence), side or stacked, 1-4 m, random facing, validated with facing-aware
  routes. `TrackCfg.pair_p/decoy_p...`, off by default; off = bit-identical rollouts (hash tests vs commit bf5389b).
- Teacher: frames of companions go into the box slots, nearest objects win (no new slot; checkpoints load unchanged). Test set: real
  boxes within 3 m displaced on 0.02-0.03% of steps. Camera: decoys render exactly like gates (own number), never flash.
- Test sets `results/gate_pairs/{testset,control}.pt` (512 courses each, seed 2026, ref_inflate 0.7/0.35); `scripts/gate_pairs_eval.py`;
  stills `media/gate_pairs/` (`scripts/gate_pairs_media.py`). Results in `results/gate_pairs/eval.jsonl` (CPU, seeds 11/12):

  | | choice | WRONG_GATE | success pairs | success control |
  |---|---|---|---|---|
  | teacher_long | 99.1-99.5% | 0.6-1.2% | 10-11% | 38-40% |
  | l1u | 100% | 0% | 15-16% | 63% |
  | l1x | 99.9-100% | 0-0.2% | 19% | 84-85% |
  | l1z | 99.9-100% | 0-0.2% | 20-22% | 86-88% |

  Teachers pick the right gate but crash on frames (HIT_GATE), worst in the hardest case (next gate beside the one just flown:
  l1z 44-52 correct vs 80-89 crashed). Spacing < 1.5 m is not worse than wider: the frame-as-box stand-in does not block the approach.
- Bank-renewal speed bug: companions searched routes for every course on every try (not only candidates); fixed (d12422a), 8192
  courses ~2 min instead of >20. refpath.shortest results unchanged (test set regenerates bit-identical).
- l1ad (Studio, PID 67484): l1z best fine-tuned with pair_p 0.3, decoy_p 0.3, pair_next 0.05 -> 0.3 over 500 iterations
  (`--pair-next-ramp`), l1z settings with old_share 0.4, route_replan 20 cap 0.5, no moving obstacles, latency walk, bank 16384 / 14400
  steps, 1500 iterations, lr decay from 600, save every 100. Command in runs/l1ad/cmd.sh. Stop rule (coordinator): control >= 84.9%
  (l1z - 2), old random hard >= 90%, gap use >= 70%, WRONG_GATE <= 1%.
- Students on the pair test set (MPS, 512 courses, seed 11; few reach a companion, so counts are small):
  student.pt: success 0% (pairs and control), choice cue on 92.4% (121 right / 10 wrong) vs off 89.0% (89 / 11), WRONG_GATE 2.1%.
  s2e: success 0.8% pairs / 2.7% control, choice cue on 93.9% (214 / 14) vs off 93.0% (173 / 13), WRONG_GATE 2.9-3.3%; neither student
  reaches a hardest-case pair. The flash cue helps the choice by only 1-3 points; both students already crash before most decisions.
- Replay videos now draw decoys (dronerl/video.py; test added). scripts/gate_pairs_flights.py makes the flight clips; tried on l1z.
- l1ad is slow under sharing (iteration 360 after 87 min, ~14 s/iteration including bank renewals while s2f and student evals ran).

## 2026-12-19 21:00 - l1ad finished (1500 iterations, 4.3 h on the shared Studio)
- Selection evals (1024 mixed pair/decoy episodes, seed 777) 55-67%; best.pt = iteration 1400 (66.4% at 1500). last.pt is better than
  best.pt on both fixed test sets, so last.pt is the candidate.
- Test sets (CPU, 512 courses, seeds 11/12; l1z = runs/l1ad/start.pt):

  | | pairs success | control success | WRONG_GATE | hardest case right / crashed | decoys right / crashed | partners right / crashed |
  |---|---|---|---|---|---|---|
  | l1z | 20.3 / 21.5% | 87.7 / 86.1% | 0.2 / 0% | 44 / 89, 52 / 80 | 515 / 48, 524 / 39 | 400 / 126, 411 / 116 |
  | l1ad best | 46.1 / 45.7% | 86.3 / 84.6% | 0 / 0.2% | 101 / 71, 101 / 67 | 614 / 2, 601 / 10 | 656 / 98, 644 / 97 |
  | l1ad last | 48.2 / 47.5% | 89.6 / 85.7% | 0 / 0.8% | 111 / 65, 106 / 54 | 620 / 2, 604 / 11 | 667 / 101, 649 / 80 |

- gen_suite on this Studio (2000 episodes): l1ad last old-hard 92.0 / 92.4%, gap use 80.9 / 80.8%, gen-2 87.4 / 85.7%; best 90.6 / 91.1%,
  81.0 / 80.6%, 86.3 / 84.6%. (l1z on the M1 Pro: old-hard 92.2 / 93.1%, gap use 81.0 / 81.0%, gen-2 86.4 / 86.2%.)
- Stop rule (control >= 84.9%, old hard >= 90%, gap use >= 70%, WRONG_GATE <= 1%): met by last.pt (and best.pt). Pair-course success
  more than doubled (21% -> 48%) but stays far below control: pair courses have ~2 companions each and the hardest case still crashes
  ~1/3 of the time; BACKWARDS failures (~20 per 512) appear near loop-backs. Not copied to checkpoints/.
- Videos: media/gate_pairs_flights/ (new folder; scripts/gate_pairs_flights.py, index flights.jsonl): l1ad last through two hardest cases
  (courses 4, 10), a decoy flight, and l1z crashing at the hardest case (course 2). Frames checked. (A first decoy clip at gate 1 showed
  almost no approach; I deleted that file from the new folder and made one at a later gate.)

## 2026-12-19 ~21:55 - l1ae started (Studio, PID 78898)
- Continues runs/l1ad/last.pt (copied to runs/l1ae/start.pt): pair_p 0.5 (was 0.3), decoy_p 0.3, pair_next 0.3 from the start, otherwise
  l1ad's command (runs/l1ae/cmd.sh), 1500 iterations, lr decay from 600, reset std 0.12, save every 100. s2f still shares the GPU.
- Stop rule: control >= 84.9%, old hard >= 90%, gap use >= 70%, WRONG_GATE <= 1%, and the pair set better than l1ad last on this machine.
- runs/l1ae/after.sh waits for the PID, then runs pair/control evaluations (CPU, seeds 11-14 = 2048 episodes each) and gen_suite
  (old_hard, gen2; 2000 episodes x 2 seeds) for l1ae last and best. l1ad last gets seeds 13-14 now, so it has 2048 episodes too.
- BACKWARDS at loop-backs: not a rule bug. Under course.py's rules BACKWARDS is going through the next gate's opening the wrong way
  (or leaving the gate just passed backwards through its opening); at a side-by-side loop-back the drone ends up behind the next
  gate's plane and some flights cut back through its opening instead of looping round in front. The partner exemption already
  lets it cross the plane outside the opening. Fixing it means flying better, not changing a rule, so no change.

## 2026-12-20 ~03:30 - l1ae finished (1500 iterations, 4.8 h, shared with s2f/s2g); evaluations (all on the Studio)
- best.pt = last.pt (iteration 1500, selection score 0.499). Pair/control: CPU, seeds 11-14 (2048 episodes); gen_suite 2000 x 2 seeds.

  | | pairs success | control success | WRONG_GATE | BACKWARDS /512 | hardest right / crashed | decoys right / crashed | partners right / crashed | old hard s11 / s12 | gap use | gen-2 s11 / s12 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | l1ad last | 47.2% | 87.1% | 0.2% | 18.8 | 413 / 258 | 2439 / 30 | 2604 / 383 | 92.0 / 92.4% | 80.9% | 87.4 / 85.7% |
  | l1ae last | 60.9% | 85.6% | 0.1% | 10.8 | 577 / 168 | 2547 / 20 | 3016 / 249 | 88.7 / 90.7% | 81.0% | 85.5 / 84.0% |

- Intermediate checkpoints, old hard (s11 / s12): 1000 78.7 / 77.1%, 1200 86.9 / 87.3%, 1400 90.2 / 89.2%, 1500 88.7 / 90.7%.
- Stop rule: control 85.6 >= 84.9 yes; gap use 81% yes; WRONG_GATE 0.1% yes; pairs better than l1ad last yes (+13.7 points, hardest-case
  crashes 258 -> 168, BACKWARDS 18.8 -> 10.8 per 512); old hard >= 90%: no, 89.7% mean (one seed above, one below; -2.5 points from
  l1ad last). Old-hard recovers only as the noise and learning rate decay (78% at 1000), so a short low-std consolidation, or a
  lower pair_p, would likely be needed to pass. Nothing copied to checkpoints/.

## 2026-12-20 04:55 - l1ag (consolidation of l1ae last) finished and evaluated; passes the stop rule
- Studio (M1 Pro was busy with the robust-physics agent's l1af evals), 03:10-04:33 beside s2g. 400 iterations, std 0.1 (reset and cap:
  max_log_std -2.3026, min -2.7), lr_max 1e-4 decaying to 1e-5 from iteration 1, pair_p 0.3 decoy_p 0.3 pair_next 0.3; runs/l1ag/cmd.sh.
- All on the Studio; pair/control CPU seeds 11-14 (2048 episodes), gen_suite 2000 x 2 seeds:

  | | pairs | control | WRONG_GATE | BACKWARDS /512 | hardest right / crashed | decoys right / crashed | partners right / crashed | old hard s11 / s12 | gap use | gen-2 s11 / s12 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | l1ad last | 47.2% | 87.1% | 0.2% | 18.8 | 413 / 258 | 2439 / 30 | 2604 / 383 | 92.0 / 92.4% | 80.9% | 87.4 / 85.7% |
  | l1ae last | 60.9% | 85.6% | 0.1% | 10.8 | 577 / 168 | 2547 / 20 | 3016 / 249 | 88.7 / 90.7% | 81.0% | 85.5 / 84.0% |
  | l1ag ckpt 200 | 59.2% | 85.1% | 0.05% | 9.5 | 578 / 187 | 2499 / 23 | 2970 / 259 | 90.1 / 90.3% | 81.0% | - |
  | l1ag ckpt 300 | 61.6% | 86.2% | 0% | 11.5 | 599 / 169 | 2546 / 20 | 3057 / 241 | 91.8 / 91.8% | 81.1% | - |
  | l1ag last (400) | 62.1% | 87.1% | 0.1% | 13.8 | 617 / 154 | 2544 / 19 | 3093 / 227 | 92.9 / 92.7% | 81.0% | 87.2 / 87.5% |

- Stop rule for l1ag last: control 87.1 >= 84.9, old hard 92.8 >= 90, gap use 81 >= 70, WRONG_GATE 0.1 <= 1: all pass; it keeps the whole
  pair gain of l1ae (62.1% vs 47.2% for l1ad last) and matches or beats l1ad last on control, old hard and gen-2. Best long-course teacher
  of this line so far. Candidate for checkpoints/ (owner's decision; nothing copied).
- Clips: media/gate_pairs_flights_l1ag/ (new folder, l1ag last, seed 11, test set): hardest-case successes on courses 1 and 2 (course 2
  is the course where l1z crashed at gates 4/5 in media/gate_pairs_flights/), a decoy success (gate 6 beside a decoy showing 7), and a
  hardest-case crash (course 17, gate 6 beside gate 5). Frames checked. In this seed, 128 hardest-case successes vs 39 crashes.

## 2026-12-19 22:55 - Tilted gates, stage 1 (worktree tilt2, branch tilt2, from worktree-agent-ae1c7d9cb278c47df d8c9b3d)
- Code (commit e224aa9): gates may be pitched and rolled (`CourseState.gate_pitch/gate_roll`, frame convention `course.to_gate`:
  yaw, then pitch about the horizontal left axis, then roll about the pass direction). Generator 2 only: `TrackCfg.tilt_share`
  (share of courses), `tilt_gates` (0.6: chance per gate before the finish), `tilt_max_deg` (pitch and roll each uniform in +-max),
  `tilt_fixed` (test sets). The finish stays upright. Tilted gates are raised where needed so the frame clears the ground and the
  2 m lead line along the pass direction stays 0.5 m off ground and ceiling. `coursegen.tilt_ok` (feasibility: leg vs pass direction
  <= 70 deg, turn onto the lead line <= 25 m/s^2 at 10 m/s, lead lines in the arena) and a tilted/rolled opening tube join validation.
  At 30 deg max it rejects 0 layouts (the height adjustment removes the only failure, lead lines under ground): mild tilts are feasible.
- Pass rule unchanged in the gate frame: whole sphere inside the (tilted) opening at the plane crossing; miss limits use the horizontal
  offset (as t1a). Reused from ae21 (t1a): the frame idea and miss-rule terms; added roll; not reused: its curriculum (steep tilts,
  horizontal gates, loops at once).
- Teacher observation: the 8 gate corners (obs 38:62) are now built from the full gate frame, so they encode pitch and roll
  (test_corner_observations_encode_tilt against float64 rotation matrices). No layout change; l1z loads unchanged.
- Renderer draws tilted gates (stills media/tilted_gates/stills_pitch_roll_both_0-30deg.png; render tests by hand geometry).
- Defaults bit-identical: a Python flag (`Track.tilted`, `Renderer.tilt`) keeps the old yaw-only code when tilt is off; fingerprints of
  two-gate, old long, gen-2 random rollouts, renders and an l1z policy rollout made from d8c9b3d match (tests/golden_tilt.py).
- Tests: tests/test_tilt.py (22: frame vs rotation matrices, pass/crash heights through a 30 deg pitched gate h <= 0.463 m by hand,
  45 deg diamond, random yaw/pitch/roll, miss, BACKWARDS, corners, generator, tilt_ok, render, golden). Full suite 349 passed.
- Bug fixed in coursegen.sample: retries with routes of different vertex counts crashed, and the 21st try raised even when it succeeded.
- Test sets results/tilt/testset_{10,20,30}.pt (512 gen-2 courses, seed 2026, 60% of gates tilted, pitch/roll/both at exactly +-level)
  and testset_0.pt (the 30 deg set, all upright): same courses in every set. scripts/tilt_eval.py.
- **t2a** started 22:46 on the M1 Max (`~/drone-ai-remote/t2a`, PID 65348): from l1z best (runs/t2a/start.pt), l1z recipe
  (old_share 0.5, gap_share 0.15, gen-2 5+2 slots, latency walk), tilt_share 0.2, tilt_gates 0.6, tilt_max_deg 10 -> 30 over 600
  iterations (`--tilt-ramp 600`), 1400 iterations, lr decay from 700, save every 100, seed 31 (runs/t2a/cmd.sh). Selection evals use
  the final 30 deg mix. ~6.3 s/iteration (sharing the GPU with another agent's gen_suite evals), ETA ~01:45.
  Watcher runs/t2a/sync.sh copies checkpoints back every 10 min. Stop rule: ordinary (gen-2 suite) success >= l1z - 2 points.

## 2026-12-20 02:30 - t2a finished; results (all on the M1 Max, MacBookPro-3, MPS)
- t2a ended 01:55 (1400 iterations, 3.0 h). Selection evals (seed 777, final mix with 20% courses tilted up to 30 deg) rose from 71% (it 100)
  to 79.1% at 1400; best.pt = iteration 1400 = ckpt_01400 (the candidate). Machine plan changed: the M1 Pro was busy with another agent's
  suite, the M1 Max was free, so every comparison below ran on the M1 Max (its l1z gen-2/old-hard figures equal the M1 Pro ones exactly).
- Tilted test sets (results/tilt/eval_m1max.jsonl; 512 courses per seed, seeds 11 / 12; tilted-gate pass = passed / reached):

  | set | l1z success | t2a success | l1z tilted-gate pass | t2a tilted-gate pass |
  |---|---|---|---|---|
  | 0 (same courses upright) | 86.9 / 85.4% | 85.5 / 84.4% | - | - |
  | 10 deg | 85.0 / 85.0% | 86.9 / 83.6% | 97.4 / 97.6% | 98.1 / 97.9% |
  | 20 deg | 85.0 / 84.8% | 85.0 / 83.6% | 97.4 / 97.4% | 97.6 / 97.7% |
  | 30 deg | 80.3 / 82.6% | 82.8 / 82.2% | 96.3 / 96.6% | 96.9 / 97.3% |

  30 deg by kind (l1z -> t2a, mean of seeds): pitch 95.5 -> 96.4%, roll 97.6 -> 97.8%, both 96.1 -> 96.9%. Failures at a tilted gate at
  30 deg: l1z 68 + 62, t2a 56 + 50; HIT_GATE 45 + 43 -> 37 + 35. Lap times unchanged (s per gate 0.83 -> 0.825).
- gen_suite (results/gen/t2a_ckpt_01400.json vs l1z_m1max.json + robust1 l1z_nominal on the same machine): old hard 91.25 / 91.35% vs
  92.2 / 93.05% (-0.95 / -1.7), gap use 81.2 / 80.9% vs 81.0 / 81.0%; gen-2 85.7 / 85.25% vs 86.4 / 86.2% (-0.7 / -0.95); gaps 1.2-3 m
  99.5-99.7% success, through 100%. Stop rule (no more than 2 points below l1z) met, narrowly on old hard seed 12.
- Verdict: mild tilts (<= 30 deg) were already mostly within l1z's reach (it loses ~4 points from the upright twin set to 30 deg, mostly
  HIT_GATE on pitched gates). t2a halves that loss (~2 points) and cuts tilted-gate crashes by ~18%, at a cost of ~1 point on ordinary
  courses. With 512 courses per seed the per-set differences (+-1.6 points s.e.) are at the edge of noise; the tilted-gate pass rates
  (~2000 tilted gates reached per set) are the firmer signal. Not copied to checkpoints/.
- Videos (media/tilted_gates/, rendered on the M1 Max, seed 11, 30 deg set): t2a_30deg_ok_course398_gate2.mp4 (pitch -30),
  t2a_30deg_ok_course69_gate2.mp4 (roll -30), t2a_30deg_fail_course14_gate2.mp4 (HIT_GATE at a +30 deg pitched gate); index flights.jsonl.
- Next step (not started): step 2 of the plan (power loop) can build on this; a longer t2a (or tilt_share 0.3) might close the remaining
  pitch gap. Students: not checked yet whether tilted gates stay visible enough to the 45 deg camera.

## 2026-12-20 02:45 AEDT - power loops (step 2 of the 3D stage), run t2l started

- Code (branch tilt2): `TrackCfg.loop_share` (default 0: nothing drawn, defaults bit-identical, golden fingerprints pass) and
  `coursegen.add_loop`, applied after the old_share merge and before tilt. An inner gate (not the first, not the finish) is listed
  twice in a row; later gates and legs move one column on; the loop leg has no obstacles. The looped gate is upright and its centre
  is at most `loop_top_z` = 8 - 0.5 - 2r high. Obstacles within 1 m of the loop's footprint (r + 1 m either way along the pass
  direction, 1.5 m sideways) are switched off.
- Feasibility: `loop_radius` = v^2/((T/W - 1) g) at 8 m/s and T/W 4, which is 2.17 m; the pitch rate v/r = 3.7 rad/s is under the
  12 rad/s limit (`loop_rate_ok`).
- Rules (course.py POWER LOOP, idea from ae21 e9cf01d, adapted): when the next gate is the gate just passed, "behind" counts only
  past `loop_overshoot` = 12 m. Crossing the plane backwards lower than the frame top (round the side or underneath) is a miss;
  backwards through the opening is BACKWARDS; the second pass is an ordinary pass. Switched on only by `Track.loops`.
- Window frame: a loop leg uses the gate's own heading. Env: no view cost or cross-track cost on a loop leg, and no mid-starts on it.
- Numbering: `student.gate_numbers(st, ids, next_gate)` shows the visit number (the next visit still to fly). The glow (student and
  video) goes by physical gate, so the looped gate flashes on both visits.
- Tests: tests/test_loops.py, with hand geometry for the circles and lines. Full suite 358 passed.
- Test set: `scripts/loop_eval.py --make-testsets` makes results/loops/loops.pt (512 gen-2 courses with one loop each, seed 2027) and
  control.pt (the same courses with the repeat removed).
- Baseline (M1 Max, seed 11), t2a ckpt_01400 on the loop set: 0.8% success, loop rate 0.8% (480 flights reached the loop).
  Loop-leg failures: mostly HIT_GROUND (217), MISSED_GATE (99), HIT_CYLINDER (78).
- t2l on the M1 Max: `runs/t2l/cmd.sh`, the t2a recipe resumed from t2a ckpt_01400. loop_share goes 0 to 0.25 over 500 iterations;
  it takes effect at bank renewals every 150 iterations. Tilt 20% at up to 30 deg; 1400 iterations; --save-every 100; about 5 s/it.
  Setup (bank build) took about 12 min. `runs/t2l/sync.sh` copies results back. Stop rule: ordinary success no more than 2 points
  below l1z.

## 2026-12-20 04:00 AEDT - t2l stopped at iteration 530; t2m (loop shaping) started

- t2l ran 530 iterations at ~7.5 s/it. Its selection evals (which use the final loop_share 0.25) fell from 60.6% (it 100) to
  54.3% (it 400); t2a ended at 79%. The policy std rose from 0.15 to 0.30.
- Evaluated on the M1 Pro, seed 11, 512 courses each (results/loops/eval_t2l_m1pro.jsonl):

  | | loop set success | loop rate | control set |
  |---|---|---|---|
  | t2a ckpt_01400 | 0.8% | 0.8% | 87.7% |
  | t2l ckpt_00400 | 2.3% | 2.7% | 81.6% |

  The loop is barely being learned, while ordinary courses lose 6 points, which breaks the stop rule.
- Stopped it (my own run; checkpoints 100–500 kept in runs/t2l).
- Diagnosis: an unshaped loop is a hard exploration problem. The progress reward to the same gate first falls while the drone
  climbs away from it, and the net shaping over the loop is zero.
- Fix: `EnvCfg.loop_shape` (default off). On a loop leg the progress target is the loop's top, 2r above the gate with
  r = (8 - 0.5 - z)/2 clamped to 1.5–3 m. Once the drone is 1.5 r above the gate the target becomes the gate again; this is
  telescoping, so switching costs nothing. The shaping is worth about 4r of progress over the loop. A test was added.
- t2m on the M1 Max (`runs/t2m/cmd.sh`): from t2a ckpt_01400, loop_shape=1, loop_share 0 to 0.15 over 300 iterations,
  1000 iterations, lr decay from 500, seed 43. Expected to end around 06:15 including the bank build.

## 2026-12-20 04:55 AEDT - t2m at iteration 200: no loops yet

- ckpt_00200 on the M1 Pro, seed 11: loop set 0.4% success, loop rate 0.4%; control 84.2% (t2a 87.7%). At that point the training
  loop share had only reached about 0.09.
- Loop-leg flights (CPU, first 16 loop courses): the drone reaches the looped gate at 14–19 m/s. It then climbs only 1–2 m (a few
  reach 4.7–6.8 m), drifts 3–10 m past the gate and turns back low. Most episodes end HIT_GROUND or HIT_GATE; a few go OUT_OF_BOUNDS
  through the ceiling or loiter.
- The feasibility check assumes an 8 m/s entry (r = 2.2 m). At 15–18 m/s and thrust-to-weight ~5 a loop needs r = 6–8 m, which does
  not fit under the 8 m ceiling. The policy has to brake before the looped gate, and nothing in the approach reward asks for that.
  Next candidates if t2m does not learn it:
  - a speed cap or braking term on the approach to a looped gate;
  - a higher ceiling for loop courses;
  - mid-starts placed just after the first pass at loop speed (scripted loop starts).

## 2026-12-20 05:00 AEDT - t2n (loop starts) started on the M1 Pro

- New `EnvCfg.loop_start` (default 0; tested): on courses with a loop, this share of resets starts 0.6 m past the looped gate,
  flying level along its heading at `loop_start_speed` (6–10 m/s), with the second visit as the next gate. This lets the policy
  practise the loop itself at a feasible entry speed.
- t2n (`runs/t2n/cmd.sh`, M1 Pro): t2m plus loop_start=0.3; 600 iterations, loop ramp 200, lr decay from 300; from t2a ckpt_01400.
  It probably cannot finish by 07:00; its state will be reported.

## 2026-12-20 06:35 AEDT - t2m results: the power loop is learned; ordinary success is 2–3 points under l1z (stop rule missed)

- t2m finished 1000 iterations at 06:20 on the M1 Max. Selection evals stayed at 58–67% until the lr decay, then reached 76.0% at
  iteration 1000.
- Final checkpoint ckpt_01000, M1 Max, seeds 11 / 12:

  | | l1z | t2a ckpt_01400 | t2m ckpt_01000 |
  |---|---|---|---|
  | loop set success (512) | – | 0.8% (s11) | 74.4 / 76.0% |
  | loop rate (of flights reaching the loop) | – | 0.8% | 84.6 / 86.8% |
  | control set (same courses, no loop) | – | 87.7% (s11, M1 Pro) | 85.9 / 88.7% |
  | gen_suite old hard (2000) | 92.2 / 93.05% | 91.25 / 91.35% | 90.1 / 90.3% |
  | gen_suite gen2 (2000) | 86.4 / 86.2% | 85.7 / 85.25% | 83.2 / 83.65% |
  | gap use | 81 / 81% | 81 / 81% | 81.1 / 81.0% |

- Loop-leg failures are mostly HIT_GATE (66 / 56 of 512): the drone clips the frame on the way back through. There are few misses.
- Stop rule (ordinary success no more than 2 points below l1z) is narrowly missed: old hard -2.1 / -2.75, gen2 -3.2 / -2.55.
  t2m is therefore not a candidate replacement. It shows that loops are learnable with loop_shape, and that more iterations or a
  lower loop share are needed to protect ordinary courses. Not copied to checkpoints/.
- Files: results/loops/eval_t2m_m1max.jsonl, results/gen/t2m_ckpt_01000.json.

## 2026-12-20 06:50 AEDT - power-loop clips; loop shape; full CPU suite after loop_start

- Clips: media/power_loops/ (new folder; README), t2m ckpt_01000, rendered on the M1 Max. Three quickest loops (1.07–1.12 s),
  the quickest at 0.25x (SLOWMO), and one HIT_GATE failure on the way back. Frames checked.
- Loop shape (128 courses, CPU): median climb 3.1 m above the gate centre, 2.3 m past the gate. The backward crossing is a median
  2.8 m above the centre and 0.94 m to the side; 46% cross within the frame's half-width, 86% within 2 m.
  Many loops are banked. The rule does not limit the sideways offset at the backward crossing. If straighter loops are wanted,
  add a lateral limit (e.g. 2 m) to the over-the-top crossing.
- Full pytest on the Studio CPU after the loop_start change (41e58eb): 360 passed, golden fingerprints included.

## 2026-12-20 06:57 AEDT - t2n result (loop starts): worse than t2m

- t2n finished 600 iterations on the M1 Pro. ckpt_00600 on the M1 Max, seeds 11 / 12:
  - loop set: 18.0 / 21.1% success; loop rate 21.1 / 24.6%;
  - control: 88.3 / 87.1%.
- t2m ckpt_01000 for comparison: loop set 74.4 / 76.0%, loop rate 84.6 / 86.8%, control 85.9 / 88.7%.
- t2n had fewer iterations (600 vs 1000) and a shorter loop ramp. Starting 30% of loop-course resets just past the gate did not
  speed up learning; the loop leg's failures are HIT_GATE and MISSED_GATE. gen_suite was not run for t2n. Not a candidate.
- results/loops/eval_t2n_m1max.jsonl. Both remote laptops are idle now.

## 2026-12-20 08:55 AEDT - three-gate power loop (owner's definition): code, test set, baseline; runs p3a-p3d started

- Element (TrackCfg.pl3_*; coursegen.add_pl3, default off, bit-identical):
  - Gate x: an inner gate, not the first or the finish, at least 6 m from the gate before it.
  - Gate x+1: h above x and side·a/2 sideways, facing the other way. My reading of the owner's text is that it is flown backwards
    (in the -d direction) at the top of the loop.
  - Gate x+2: side·a sideways at x's height, facing like x.
  - Left/right 50/50. h and a are each either touching (1.72 m = outer frame width, chance 0.3) or uniform in 1.72–5 m.
  - x drops so that x+1's frame stays 0.1 m under the ceiling.
  - The two new legs have no obstacles. Obstacles within 1.5 m of the footprint are switched off; courses whose other gates come
    within 3 m of the element keep none. The three gates stay upright.
- Feasibility (coursegen.pl3_speed/pl3_ok): a circular loop of diameter h at thrust-to-weight 4 allows v <= sqrt(3 g h/2), which is
  5.0 m/s for touching frames, at a pitch rate of 5.9 rad/s (limit 12). The top needs v >= sqrt(g h/2).
  The approach lead of 6 m leaves room to brake.
- Pass rule: unchanged course logic. x+1 is an ordinary gate with yaw + pi; it passes going -d, and going +d through it is
  BACKWARDS. Tests (tests/test_pl3.py, hand-built corkscrews) cover:
  - all four gates passed for left/right, touching and wide spacings;
  - x+1 passed in reverse (BACKWARDS);
  - turning round x+1's side (MISSED_GATE);
  - skipping the top (MISSED_GATE);
  - a flat U-turn back through x (fails);
  - feasibility by hand, generator geometry, and the shaping waypoint.
- Numbering/LEDs: three distinct gates, so per-slot numbering and the glow are already correct.
- Observation frame inside the element: the next gate's heading. View and cross-track costs are off on element legs, and there are
  no mid-starts there. `EnvCfg.pl3_shape` makes the progress target first a point r = h/2 on the gate's approach side, then the gate.
- Render check (stills): x+1 draws correctly and the inverted FPV renders. Inverted 2 m before x+1, the 45-degree camera (which then
  looks down) shows x+1 only at the bottom edge of the image. This matters for students.
- Full pytest on CPU: 372 passed, golden fingerprints unchanged.
- Test set: scripts/pl3_eval.py --make-testsets builds results/pl3/pl3.pt (512 courses, seed 2028; left 257, right 255; touching up
  161, sideways 155, both 43) and control.pt (the element removed).
- Baseline on the Studio (MPS), seeds 11 / 12:

  | | pl3 set success | element rate | control |
  |---|---|---|---|
  | t2m ckpt_01000 | 0.6 / 0.8% | 0.9 / 1.2% | 87.1 / 86.5% |
  | t2a ckpt_01400 | 0.0 / 0.0% | 0.0 / 0.0% | 88.3 / 87.1% |

- Runs: 1200 iterations each, pl3_share ramped over 300, lr decay from 600, --save-every 100; t2m recipe otherwise, no same-gate loops:

  | Run | Machine | Start | pl3_shape | pl3_share | Seed |
  |---|---|---|---|---|---|
  | p3a | Studio | t2m ckpt_01000 | on | 0.2 | 51 |
  | p3b | M1 Max | t2a ckpt_01400 | on | 0.2 | 52 |
  | p3c | M1 Pro | t2m ckpt_01000 | off | 0.2 | 53 |
  | p3d | loaned M1 Max (192.168.0.47, ~11 MB of code) | t2m ckpt_01000 | on | 0.35 | 54 |

  The Studio runs at about 2 s/it. Watchers copy back every 10 min (runs/p3*/sync.sh).

## 2026-12-20 09:25 AEDT - pl3 spacing bug fixed (touching = 1.92 m, not 1.72 m); test set rebuilt; p3a-p3d restarted

- Bug (found by the coordinator): coursegen hard-coded OUTER = 2 (0.76 + 0.10). The 0.10 is gate_depth; the frame width
  gate_border is 0.20. Touching frames are therefore 2 (0.76 + 0.20) = 1.92 m apart. At 1.72 m adjacent frames overlapped by 0.20 m.
- Fix:
  - `coursegen.pl3_outer(cfg)` reads the width from the config.
  - TrackCfg pl3_vert / pl3_lat now default to (1.92, 5.0), and spacings are clamped to at least the outer width.
  - New test `test_touching_frames_are_exactly_adjacent`: the shared edge line is at distance 0 from both frames, and 1 cm beyond it
    is clear of one frame and on the other (via the course's own frame distance). The generator's touching spacings are exactly 1.92 m.
- Feasibility for touching frames is now h = 1.92: v <= 5.32 m/s at thrust-to-weight 4, pitch rate 5.5 rad/s.
- Full CPU pytest: 373 passed, golden unchanged.
- The old test set and baseline moved to results/pl3/bad_spacing_1.72/. The rebuilt results/pl3/{pl3,control}.pt has the same seed
  and courses (left 257 / right 255; touching up 161, sideways 155, both 43).
- t2m ckpt_01000 baseline on the fixed set (Studio), seeds 11 / 12:
  - pl3: 0.2 / 0.4% success; element 0.3 / 0.6% of 324 / 325 reaching x; x+1 reached 3.1 / 1.9%;
  - element failures: MISSED_GATE ~194, HIT_GATE ~92, OUT_OF_BOUNDS ~38;
  - control: 87.7 / 86.3%.
- The first p3a-p3d (barely started, with the 1.72 m spacing) were stopped. Their folders are kept as runs/p3*_bad_spacing (local
  and remote). p3a-p3d were restarted at 09:15 with the same commands on the same machines.

## 2026-12-20 09:35 AEDT - pl3 runs: progress

- Speeds: p3a (Studio) 3.2 s/it, ETA ~10:05. p3b (M1 Max) 7.1 s/it, p3c (M1 Pro) 7.2 s/it, p3d (loaned) 6.1 s/it, ETA ~11:15–11:30.
- p3a on the pl3 set (Studio, seed 11):

  | Checkpoint | Success | Element (of flights reaching x) | x+1 reached | Control |
  |---|---|---|---|---|
  | ckpt_00200 | 2.1% | 3.9% (of 307) | 15% | – |
  | ckpt_00500 | 44.3% | 63.3% (of 406) | 81% | 77.5% |

  At ckpt_00500: touching 73%, 1.92–3 m 66%, 3–5 m 53%; left 74%, right 52%. Element failures are almost all HIT_GATE (132).
  Control is down 10 points while the learning rate is high; the decay starts at iteration 600.

## 2026-12-20 10:05 AEDT - numbered gates and LEDs in the pl3 clips; signs beside stacked gates

- The preview clips (media/power_loops_3gate_preview) showed plain gates for two reasons.
  - Gate numbers and the orange numbered look are appearance options of the course config (`CourseCfg.numbers`, renderer only).
    scripts/pl3_media.py (like loop_media/tilt_media) built `TrackCfg(layout=st)` without numbers=True.
  - LED strips in replays need `flight["leds"] = True` (video.py), which moving_media sets and my scripts did not.
  - Nothing in the pl3 code path or the test set suppressed them.
- Fix: pl3_media.py draws numbers and LEDs by default (`--plain` for the old look).
- Found on the way: the 1.5 m number sign stands on top of the frame, so with a gate stacked above (x+1 over x and x+2, close
  spacing) the sign stood inside the upper gate. The renderer now puts the sign beside the frame, on the side away from the upper
  gate (`render.sign_sides`), only when the course can have stacked gates (pl3), so other renders are bit-identical.
- Full CPU pytest: 375 passed, golden unchanged.
- Tests:
  - `test_numbers_and_flash_follow_the_element`: Sensors.gate_glow and gate_numbers show numbers 1–4, and the flash moves from
    x to x+1 to x+2.
  - `test_signs_move_beside_stacked_gates`: hand geometry for touching left/right and wide spacings.
- Student-camera check (96 px Sensors, numbered, LEDs, bright and dark flash phases) at x, inverted before x+1, and before x+2:
  - the numbers are readable at 5 m;
  - x+1's sign is out of view when inverted 2.5 m before it, because the 45° camera looks down;
  - the next gate's strip is brighter in the bright phase.
- An intermediate render with signs on top was moved to media/archive/power_loops_3gate_preview_numbered_signs_on_top.
- New preview: media/power_loops_3gate_preview_numbered/ (README).

## 2026-12-20 12:50 AEDT - loaned Mac returned; pl3 comparison moved to the M1 Pro

- The loaned M1 Max (192.168.0.47) was returned to its owner at about 12:20 and is no longer reachable. p3d had finished at 12:09,
  and its checkpoints (ckpt_00100–01200, best, last, metrics, log) were already copied back into runs/p3d.
- The comparison chain started there (p3a/p3b/p3d on pl3+control, then gen_suite) is lost. No results came back, so nothing from that
  machine will be mixed into the comparison. Its ~180 MB under ~/drone-ai-remote/pl3 stays there.
  runs/p3d/sync.sh is marked as not to be rerun.
- Whole comparison now on the M1 Pro only (`~/drone-ai-remote/pl3/runs/cmp/chain.sh`, waiting for p3c to end, ~13:10):
  - p3a–p3d ckpt_01200 on pl3 + control, seeds 11 / 12;
  - t2m ckpt_01000 on both sets;
  - gen_suite old_hard + gen2 (2000 episodes) for p3a–p3d and l1z best.
- Machines: the Studio runs s2h (another agent) until ~15:05, so only light CPU work there. The Noahs M1 Max runs s2i: not used.
- Earlier progress: p3a ended 10:16, p3b 11:49, p3d 12:09. Their last selection evals (1024 episodes, final pl3 mix) were
  p3a 74.0%, p3b 74.5%, p3d 78.1%.

## 2026-12-20 14:05 AEDT - three-gate power loop: M1 Pro comparison (all numbers from this one machine)

All runs: 1200 iterations from the given start, final checkpoint ckpt_01200. pl3 = fixed test set, 512 courses, each with one
three-gate element; control = the same courses with the element removed. Seeds 11 / 12. Files: results/pl3/cmp_m1pro/.

| ckpt | pl3 success | element rate | x+1 reached→passed | control | old_hard s11/s12 | gen2 s11/s12 | s/gate (gen2) |
|---|---|---|---|---|---|---|---|
| l1z best (reference) | – | – | – | – | 92.20 / 93.05 | 86.40 / 86.20 | 0.821 |
| t2m ckpt_01000 (start) | 0.2 / 0.4 | 0.3 / 0.6 | 2.8 / 2.2% | 88.1 / 86.5 | (90.1 / 90.3 earlier) | (83.2 / 83.65 earlier) | |
| p3a (t2m, shape on, share 0.2) | 72.1 / 71.5 | 87.7 / 84.3 | 95.0 / 93.2% | 86.7 / 89.6 | 91.60 / 89.55 | 85.35 / 86.40 | 0.819 |
| p3b (t2a start, shape on, 0.2) | 72.9 / 70.7 | 88.0 / 84.9 | 95.7 / 94.2% | 84.2 / 86.1 | 91.75 / 91.45 | 82.60 / 84.10 | 0.828 |
| p3c (t2m, shape OFF, 0.2) | 72.1 / 69.5 | 87.8 / 86.2 | 94.4 / 93.1% | 87.5 / 85.4 | 89.35 / 89.30 | 84.70 / 83.40 | 0.826 |
| **p3d (t2m, shape on, share 0.35)** | **79.3 / 81.2** | **91.9 / 92.7** | **97.2 / 97.5%** | **89.8 / 89.3** | **93.05 / 93.30** | **87.00 / 86.85** | 0.829 |

- p3d's element rate by spacing (s11 / s12): touching 93.7 / 96.6%, 1.92–3 m 90.2 / 89.2%, 3–5 m 91.7 / 91.8%.
  By side: left 92.8 / 92.5%, right 91.1 / 92.9%. The left/right imbalance seen in p3a at iteration 500 is gone.
- **Stop rule (within 2 points of l1z on ordinary courses):** p3d passes. It is at or above l1z on old_hard (+0.85 / +0.25) and on gen2
  (+0.6 / +0.65). It costs 1–2% more time per gate (0.829 vs 0.821 s on gen2; 0.827 vs 0.809 s on old_hard).
  p3a fails on old_hard s12 (89.55 vs 93.05, -3.5); p3b fails on gen2 s11 (82.60, -3.8); p3c fails on old_hard (-2.85 / -3.75) and gen2 s12 (-2.8).
- A larger element share (0.35) is better on every measure. Waypoint shaping matters little at share 0.2 (p3a vs p3c, within noise on pl3), but
  without it ordinary courses are 2–3 points worse. Starting from t2a instead of t2m changes nothing on pl3 but is worse on gen2.
- **Pick: p3d ckpt_01200** (runs/p3d/ckpt_01200.pt). Not copied to checkpoints/.
- t2m's earlier old_hard / gen2 figures were measured on the Studio and are shown in brackets for context only.
- The chain's waiter printed "CHAIN DIED" as a race: chain.sh had already exited after "CHAIN DONE". All results are complete.

## 2026-12-20 14:30 AEDT - final three-gate power-loop clips (media/power_loops_3gate/)

- Six clips of p3d ckpt_01200, rendered on the M1 Pro with numbered gates and LEDs (test set, seed 11):
  - left and right successes with both spacings touching (0.91 s, 1.04 s);
  - left and right successes with both spacings ≥ 3 m (0.95 s, 1.10 s);
  - a quarter-speed slow-mo of the touching-left flight;
  - one HIT_GATE failure on the top gate (right side, 2.0 / 2.1 m).
- I checked contact sheets of every clip: numbers readable, the counter steps x → x+1 → x+2, the FPV inset is inverted near the top
  gate, and the failure clip shows the strike on x+1's frame.
- New `pl3_media.py --prefer both` (both spacings touching); the old `touching` means either spacing touching.
- The M1 Pro copy at ~/drone-ai-remote/pl3 now has the current dronerl/ and scripts/.

## 2026-12-20 15:00 AEDT - "time to learn the power loop" experiment: set up, then cancelled by the owner

- Requested by the coordinator. Arm A: camera-only RL from scratch on the Studio, another agent. Arm B: a from-scratch privileged
  teacher on the M1 Max (mine), then a from-scratch student from another agent.
- Written before the cancel (kept, unused):
  - `TrackCfg.pl3_room` (default off, so courses are bit-identical): gen courses draw at most max_gates - 2 gates, so the element
    always fits.
  - `dronerl.track.PRESETS["pl3_family"]`: gen 1, 3-4 drawn gates + the element = 5-6 gates, pl3_share 1 (100% element share at
    every difficulty, measured on 2048 courses), full spacing range. Only the normal difficulty curriculum; no spacing ramp.
  - `train.py --preset NAME` (implies --long).
  - `pl3_eval.py --make-family / --sets family / --numbers`. The test set results/pl3/family.pt is built: 512 courses, seed 2029,
    253 x 5 and 259 x 6 gates, left 271 / right 241.
  - `scripts/bench_machine.py`: 8192-env steps/s with a policy forward, plus a 1024-env camera render. Never completed a run.
  - Test `test_family_preset_always_has_one_element`. test_pl3/test_tilt/test_track: 51 passed; golden fingerprints unchanged.
- Cancelled by the owner at about 15:00 (and arm A with it). I stopped the only job I had started: a CPU smoke test of
  bench_machine.py on the Studio. No training, benchmark or eval was ever started on the M1 Max or the M1 Pro, and the other agents
  had not been sent a config.

## 2026-12-20 20:45 AEDT - teacher chain step 1: split-S element, test set, baseline, runs sp1a-c

The owner's new plan: one teacher learns the course types one after another on the laptops, while the Studio's student distils from
each finished teacher. Step 1 is the standard split-S (owner confirmed): U above L, facing opposite ways; through U, a half-roll and a
descending half-loop, back through L.

- **Generator** (`coursegen.add_split`, TrackCfg `split_*`, default off; golden fingerprints unchanged):
  - an inner gate (not the first, not the finish) becomes U, at its place and heading;
  - L goes split_vert below it: touching 1.92 m with chance 0.3, else uniform 1.92–4.5 m. It sits up to ±0.5 m to the side and faces back;
  - the rest of the course turns about U, so the leg after L leaves 25–65° left or right of straight back (50/50), with its obstacles;
  - `split_heights`: L's centre ≥ 1.2 m, U's frame top 0.1 m under the ceiling, the middle kept at the old gate's height;
  - `split_ok` (feasibility): the half-loop circle of diameter h at thrust-to-weight 4, v ≤ sqrt(3 g h / 2) and pitch rate ≤ 12 rad/s;
  - legality, up to 4 placements tried:
    - lead ≥ 8 m from the gate before U;
    - approach and exit slopes ≤ 0.7;
    - the arena;
    - the course before U and the turned course after L stay 3 m apart in 3D (sampled legs, except within 2.5 m of the element);
    - nothing within h/2 + 1.5 m of the half-loop, and no other gate within h/2 + 3 m;
  - obstacles within 1.5 m of the element are switched off. U and L stay upright.
  - No split-S on courses with a three-gate or same-gate loop. add_pl3 now also skips courses with a same-gate loop; with
    loop_share 0 nothing changes.
- **Detection:** `track.split_legs`. Every split-S leg is also a `pl3_legs` leg (close in plan, facing opposite), so the three-gate loop's
  leg frame, pl3_shape waypoint, view/cross-track exemptions and no-mid-start rules apply to the U -> L leg. Track.pl3 and the
  renderer's stacked-sign rule switch on with split_share. Number signs: L's sign moves beside its frame (U is above).
  Numbering and LEDs are per visit (no repeats here).
- **Tests:** tests/test_split.py, 13 tests:
  - hand-built paths (line, vertical half-circle, line) pass U, L and the finish at 1.92/3/4.5 m, with L offset ±0.4;
  - L counts only flown back; U flown back is BACKWARDS;
  - a flat U-turn back through U fails; coming back beside L is MISSED_GATE;
  - feasibility and heights by hand; generator geometry (spacing, offset, exit angle, lead, clearance, upright);
  - no element without a spare column; signs and numbers.
  Full suite: 389 passed.
- **Test set:** results/split/split.pt via `scripts/split_eval.py --make-testset`. 512 courses, dense 5+2 slots, full difficulty,
  seed 2030, 4–12 gates. Spacing: touching 131, 1.92–3 m 163, 3–4.5 m 218. Exit left 246, right 266.
  A first version also allowed U at the finish (a third of the courses); it was discarded before any use.
- **Baseline** (M1 Pro, seeds 11 / 12; results/split/eval_baseline_m1pro.jsonl):

  | ckpt | split set success | reached U | L passed after U |
  |---|---|---|---|
  | p3d ckpt_01200 | 10.4 / 8.2% | 154 / 145 | 35.7 / 31.7% |
  | l1z best | 1.4 / 1.4% | 219 / 213 | 3.2 / 3.3% |

  Most of p3d's failures are HIT_GATE before U.
- **Runs** (20:38, fine-tune from p3d ckpt_01200, 4096 envs, 1200 iterations, lr decay from 600, --save-every 100):
  - course mix: old_share 0.5, gap 0.15, tilt 20%, same-gate loops 0.1, three-gate loops 0.3, then split_share. At split_share 0.4
    that is about 21% split-S, 22% three-gate, 10% same-gate loop and 47% ordinary courses;
  - shaping: pl3_shape=1, loop_shape=1;
  - sp1a: M1 Max, split 0.4, ramped over 300 iterations, seed 61;
  - sp1b: M1 Max, split 0.4 from the start, seed 62;
  - sp1c: M1 Pro, split 0.6, ramped over 300, seed 63.
  Watchers: runs/sp1*/sync.sh in this session.
- `train.py --split-ramp N`.
- 21:10 `scripts/split_media.py` (clips of split-S elements, from the split set). Smoke test with p3d on the M1 Pro, written to /tmp and
  deleted afterwards. Its frames are correct: through U, the onboard view inverted, back through L, L's number sign beside its frame,
  the counter stepping. The comparison chain is queued on the M1 Max (runs/cmp/chain_split.sh); it waits for sp1a/b and for sp1c's final
  checkpoint.

## 2026-12-21 01:50 AEDT - split-S runs sp1a-c finished; M1 Max comparison

sp1a, sp1b and sp1c finished at about 00:54 (1200 iterations, about 3.7 h). The comparison ran on the M1 Max (Noahs) only, on the final
checkpoints ckpt_01200, seeds 11 / 12. Files: results/split/cmp_m1max/ (split_set, pl3_set, loops_set, gen_suite json).
The pl3 and loops jsonl files share a name on the remote; I renamed them when copying.

| ckpt | split success | U→L element | pl3 element | same-gate loop | old_hard | gen2 | s/gate gen2 |
|---|---|---|---|---|---|---|---|
| l1z best | – | – | – | – | 92.20 / 93.05 | 86.40 / 86.20 | 0.821 |
| p3d 1200 | 10.4 / 8.2 | 35.7 / 31.7 | 91.9 / 92.7 | 33.6 / 31.8 | 93.05 / 93.30 | 87.00 / 86.85 | 0.829 |
| sp1a 1200 | 76.6 / 75.8 | 94.2 / 95.5 | 95.6 / 97.0 | 93.4 / 93.7 | 89.10 / 89.25 | 84.00 / 83.85 | 0.817 |
| sp1b 1200 | 75.8 / 76.2 | 95.4 / 96.6 | 93.8 / 95.8 | 96.2 / 96.0 | 91.15 / 90.40 | 84.35 / 83.40 | 0.831 |
| sp1c 1200 | 77.9 / 78.1 | 97.4 / 96.9 | 93.1 / 95.2 | 93.5 / 93.8 | 91.10 / 90.85 | 85.00 / 86.50 | 0.826 |

- On this machine l1z and p3d give exactly the M1 Pro's gen_suite numbers (both are M1 GPUs).
- sp1c by spacing: touching 98%, 1.92–3 m 98%, 3–4.5 m 95–96%; left and right exits 95–99.5%.
  The remaining element failures are almost all HIT_GATE.
- p3d had forgotten the same-gate loop (33%; it was never trained on it). The new mix brings it back to 93–96%.
- Pass rule (ordinary courses within 2 points of l1z, per seed):
  - sp1a fails (old_hard -3.1 / -3.8; gen2 -2.4);
  - sp1b fails (old_hard s12 -2.65; gen2 -2.05 / -2.8);
  - sp1c misses by 0.2 on old_hard s12 (-1.1 / -2.2; gen2 -1.4 / +0.3). On the two-seed mean it is within (-1.65 / -0.55).
- Next: sp1c ckpt_01000 and ckpt_01100 are being checked on the M1 Max. The sp1c clips are rendering on the M1 Pro into
  media/split_s/. Main has been asked to choose: accept sp1c on the mean, or a short consolidation run.
- 01:55 sp1c ckpt_01000 is far worse on ordinary courses (old_hard 82.35 / 83.5, gen2 not finished), so I stopped the check of
  ckpt_01100 (the trend makes a strict pass very unlikely). Main's decision: hand sp1c ckpt_01200 to the student agent (a5aaf; done,
  md5 3edc634d...). The 0.2-point miss is within noise.
- 01:54 Consolidation runs from sp1c ckpt_01200, 400 iterations, lr_max 2e-4 decaying from iteration 100, std reset to 0.1 with final
  std 0.1, --save-every 100, watchers in this session. The goal is a strict pass on ordinary courses as the base for the next element.
  - sp1d (M1 Max, seed 64): old_share 0.65, loop 0.08, pl3 0.25, split 0.45, tilt 0.2;
  - sp1e (M1 Pro, seed 65): sp1c's mix unchanged.
- 02:10 media/split_s/ (sp1c ckpt_01200, M1 Pro, numbered gates + LEDs): touching left/right, wide (4.4 / 3.4 m) left/right, a
  quarter-speed slow-mo, and one HIT_GATE failure on U's frame. I checked contact sheets of every clip (U, the inverted onboard view, L
  with its sign beside the frame, the counter) and wrote a README. Copied into the main repo's media/split_s/ with cp -n.

## 2026-12-21 04:20 AEDT - consolidation sp1d / sp1e: sp1e ckpt_00400 passes strictly

Both runs: 400 iterations from sp1c ckpt_01200 at low lr. sp1d (M1 Max) finished 02:54 and sp1e (M1 Pro) 03:39. All evaluated on the
M1 Max, seeds 11 / 12, like the sp1a-c table. Files: results/split/cmp_m1max/*sp1d*, *sp1e*.

| ckpt | old_hard | gen2 | s/gate gen2 | split success | U→L | pl3 element | same-gate loop |
|---|---|---|---|---|---|---|---|
| l1z best | 92.20 / 93.05 | 86.40 / 86.20 | 0.821 | – | – | – | – |
| sp1c 1200 | 91.10 / 90.85 | 85.00 / 86.50 | 0.826 | 77.9 / 78.1 | 97.4 / 96.9 | 93.1 / 95.2 | 93.5 / 93.8 |
| sp1d 300 | 89.00 / 88.20 | 84.60 / 85.05 | 0.817 | 77.1 / 77.7 | 97.4 / 95.8 | 94.4 / 96.4 | 97.5 / 96.3 |
| sp1d 400 | 90.95 / 90.35 | 85.70 / 86.00 | 0.819 | 79.5 / 77.9 | 96.2 / 95.8 | 92.7 / 93.7 | 95.7 / 97.3 |
| sp1e 300 | 90.35 / 90.25 | 83.15 / 85.15 | 0.811 | 77.9 / 78.1 | 94.8 / 97.6 | 94.9 / 97.1 | 94.3 / 94.6 |
| **sp1e 400** | **92.65 / 92.00** | **86.45 / 86.85** | **0.819** | **80.3 / 79.3** | **96.3 / 97.2** | **95.8 / 96.9** | **94.2 / 93.8** |

- **sp1e ckpt_00400 passes every part of the rule.**
  - Ordinary courses within 2 points of l1z on every seed (old_hard +0.45 / -1.05, gen2 +0.05 / +0.65), and slightly faster per gate.
  - pl3 element 96–97% (≥ 88%).
  - Split-S 96–97% element and about 80% course success.
  - It also keeps the same-gate loop at 94%.
  - It becomes the base for the next element of the chain (runs/sp1e/ckpt_00400.pt, md5 in the message to main).
- sp1d (more ordinary courses, element shares slightly lower) did not fix old_hard (seed 12 -2.7). So sp1c's mix with only the low lr
  consolidated better than a shifted mix did.
- The student agent (s2l, started 01:57 from sp1c) has been told about sp1e. It checks with main whether to switch.

## 2026-12-21 05:00 AEDT - next chain element prepared: gate pairs and decoys (not launched; waiting for the owner)

- **Merged** branch worktree-agent-ae1c7d9cb278c47df (l1ae/l1ag results, clips in media/gate_pairs_flights_l1ag/, LOG) into tilt2
  as 9dfb414. The pairs/decoys code (companions.py, gate_pairs_eval/media, test sets) was already in tilt2 from the common base
  d8c9b3d. The LOG.md conflict kept both sides, the branch's entries first.
- **Clash found and fixed:**
  - 116 of the 512 pairs-test courses hold a flipped "next gate" pair: two consecutive gates side by side, facing opposite ways.
    `pl3_legs` took those as three-gate-loop legs, so on tilt2 they would have got the element's leg frame, waypoint shaping, cost
    exemptions and no mid-starts.
  - Now pl3_legs and split_legs skip a leg whose two gates are companions (`mate`), and `companions.add` leaves out courses that hold a
    loop, three-gate loop or split-S.
  - Afterwards the pairs and control sets have 0 element legs; the split and pl3 sets are unchanged (512 / 512).
  - Sampling a pairs-only mix (pair/decoy 0.6, ref_path) gives a hash identical to the merge commit.
  - Tests: two in test_split.py (a mated leg is no element leg; no companions on element courses). Full suite 391 passed, golden
    fingerprints unchanged.
- **Baselines** (M1 Max, MPS, seeds 11 / 12, gate_pairs_eval; results/gate_pairs/eval_chain_m1max.jsonl):

  | ckpt | pairs success | control | WRONG_GATE | hardest right / crashed | decoys right / crashed |
  |---|---|---|---|---|---|
  | sp1e 400 | 19.7 / 18.9 | 85.7 / 86.1 | 0 / 0.2 | 40 / 89, 45 / 93 | 546 / 42, 542 / 35 |
  | l1ag last | 62.7 / 60.4 | 85.5 / 88.5 | 0 / 0.2 | 159 / 44, 156 / 35 | 635 / 3, 636 / 3 |

  l1ag reproduces its own branch's figure (62.1% on CPU, seeds 11-14), so the merge did not change the pairs rules. sp1e picks the
  right gate but crashes around companions, mostly in the hardest case.
- **Prepared, not launched:**
  - runs/sp2a/cmd.sh (M1 Max): sp1e's mix + pair_p = decoy_p = 0.4, pair_next 0.3;
  - runs/sp2b/cmd.sh (M1 Pro): the same with 0.6;
  - both from sp1e ckpt_00400 (start.pt copied), 1200 iterations, lr decay from 600, --save-every 100, watchers in sync.sh;
  - runs/sp2c/cmd.sh: the sp1e-style consolidation of the better one (400 iterations, lr_max 2e-4).
  - Measured mix on 512 courses: split 35%, pl3 22%, same-gate loop 7%, companions 19% (at 0.3) to 26% (at 0.5), plain 16% to 10%.
  - Live route replanning from the l1ag recipe is dropped: it only rewrites legs with moving obstacles, so without them it changes nothing.

## 2026-12-23 15:45 AEDT - new chain element: the dive (5 gates), implemented and tested

Owner's sketch: gate 1 upright, flown level; gates 2, 3, 4 flat (pitch -90 deg, flown straight down), stacked on one vertical line;
gate 2's near edge meets gate 1's bottom bar and extends forward; gate 5 upright again, hanging from gate 4's far edge, flown
forward in gate 1's direction. The element ends lower than it starts.

- **Geometry chosen** (coursegen.add_dive, TrackCfg dive_* fields; one existing gate k becomes gate 1, four new gates follow):
  - joints: a flat gate's mid-plane sits on the upright bar's centre line, 0.76 + 0.10 = 0.86 m below gate 1's centre (dive_joint);
    its centre is 0.05 + 0.96 = 1.01 m beyond gate 1's plane (dive_step), so the frames touch exactly (gate 1's frame face at +0.05,
    gate 2's outer edge at +0.05). Gate 5 mirrors this under gate 4's far edge: 2.02 m beyond gate 1's plane, 0.86 m below gate 4.
  - spacing between the flat gates (2 -> 3 and 3 -> 4, equal): 0.6 m (the tightest, chance dive_touch 0.3) or uniform 0.6-2.0 m.
    Not "touching": frames lying on each other (0.1 m) would be one thick gate and a fast drop could cross two planes in one 10 ms
    step. 2.0 m is the most the 8 m ceiling allows with gate 5 at the floor (span gate 1 -> gate 5 = 1.72 + 2 h m; gate 1's frame top
    0.1 m under the ceiling, gate 5's centre >= dive_floor 1.2 m, frame bottom 0.24 m above the ground).
  - gate 1 and gate 5 line up sideways (same vertical plane along the heading); all five gates share gate k's yaw.
  - heights: the element's middle stays at gate k's old height where it fits (dive_heights).
  - the rest of the course moves 2.02 m forward with gate 5 (gates and their legs' obstacles); gate 1 may be the finish (then gate 5 is).
  - rules: gate 1 at least dive_lead 8 m (plan) after the gate before it, slopes in and out <= 0.7, other gates 3 m from the element,
    the course before gate 1 and the moved course after gate 5 dive_clear 3 m apart, obstacles within 1.5 m of the element switched
    off; up to dive_tries 4 placements; no dive on courses with a loop, three-gate loop or split-S, or moving obstacles; tilt skips the
    five gates; companions skip dive courses. dive_share 0: no random numbers drawn (bit-identical).
- **Checks:** flat gates use the tilted-gate frame (course.to_gate, pitch -90: pass direction straight down). Track tests the frames of
  the nearest two gates (as with companions) on dive configs, and dive legs (to gates 2-5) take the element's heading as their frame.
  No view or cross-track cost and no mid-starts on dive legs. Optional shaping EnvCfg.dive_shape: on a dive leg the progress target is
  first dive_wp 0.6 m before the gate along minus its pass direction (above a flat gate; 0.6 m short of gate 5), then the gate.
- **Feasibility** (scripts/dive_pilot.py, results/dive/pilot.json; dronerl.pilot.DivePilot: scripted path through every gate along its
  3D pass direction, geometric tracking controller, nominal physics, through the real checks): all 8 hand-built courses (spacing 0.6 /
  1.0 / 1.5 / 2.0 m, exit straight or turning 40 deg) flown with every gate passed and success. Peak thrust 2.9-3.5 g (nominal 6.0;
  under the 4:1 low end of the airframes), peak body rate 9.2-9.7 rad/s (limit 12), speed 1.6-1.9 m/s through gate 1 and 2.6-4.5 m/s at
  gate 5, closest frame clearance 0.41-0.49 m. Touching frames are flyable at nominal thrust-to-weight: no larger minimum spacing needed.
  Analytic bound (coursegen.dive_speed): the pull-out of radius ~0.86 m allows <= 5.0 m/s at 4:1, pitch rate 5.8 rad/s.
  Clips: media/dive/pilot_dive_spacing{0.6,2.0}m.mp4 and _SLOWMO_0.25x versions (new folder).
- **Tests:** tests/test_dive.py, 19 tests, hand geometry: a dive path through the touching frames passes all 6 gates (0.6 / 1.0 / 2.0 m
  and yawed); a flat gate climbed through is BACKWARDS; dropped past beside it is MISSED_GATE; edge at 0.55 m passes, at 0.64 m HIT_GATE;
  cutting the joint is HIT_GATE; falling past gate 3 beside it is MISSED_GATE; leg detection; leg frame; heights and speed by hand;
  generator geometry (offsets, heights, pitches, obstacles 1.5 m clear, other gates 3 m clear, tilt skipped); dive_share 0 identical;
  the shaping waypoint; the scripted pilot through the tightest dive. **Full suite: 410 passed** (391 + 19), golden fingerprints unchanged.
- **Test set** results/dive/dive.pt (scripts/dive_eval.py --make-testset): 512 generator-1 courses, dense obstacles, full difficulty,
  CPU, seed 2031; spacing 0.6 m 155, 0.6-1.3 m 164, 1.3-2.0 m 193; gate 5 the finish on 130; 7-12 gates; gate 1 = gate 2-8.
  Reports success, element rate given gate 1 reached and given gate 1 passed, per-gate rates in the element, by spacing, lap, reasons.
- **Training mix** (measured, 1024 courses, sp1e's --track plus the dive):
  - + dive_share 0.6: dive 9.5%, split 32.7%, pl3 21%, same-gate loop 8.1%, plain 28.7%;
  - + dive_share 1.0: dive 15.6%, split 32.7%, pl3 21%, loop 8.1%, plain 22.6%;
  - + dive_share 1.0, split 0.45, pl3 0.25: dive 24.1%, split 23.8%, pl3 17.9%, loop 8.1%, plain 26.1%.
  (Elements are drawn in turn on the courses still free: a dive needs 4 spare columns, so only courses of up to 8 gates get one.)

## 2026-12-23 15:44 AEDT - dive baselines; teacher runs dv1a / dv1b launched (M1 Max)

- **Baselines on results/dive/dive.pt** (M1 Max = Noahs-MacBook-Pro, reports itself as MacBookPro-3.modem; MPS; seeds 11 / 12;
  results/dive/eval_baseline_m1max.jsonl):

  | ckpt | success | element (reached gate 1) | gate 1 | gate 2 | gate 3 | gate 4 | gate 5 | gate pass rate |
  |---|---|---|---|---|---|---|---|---|
  | sp1e 400 | 0.0 / 0.0 | 0.0 / 0.0 (489 / 493) | 95.9 / 95.5 | 0 / 0 | – | – | – | 0.783 / 0.785 |
  | l1z best | 0.4 / 0.2 | 0.4 / 0.2 (485 / 491) | 86.2 / 84.7 | 5.0 / 5.1 | 19 / 14 (21) | 2 of 4 / 1 of 3 | 2 / 1 | 0.783 / 0.782 |

  sp1e flies through gate 1 and then fails at gate 2 every time (MISSED_GATE ~55%, HIT_GATE ~29%, OUT_OF_BOUNDS ~13%): it carries
  on level over the flat gate. The element has to be learnt from nothing.
- **M1 Pro unreachable** (ssh port 22 timed out repeatedly 15:20-15:45; ping answers at ~600 ms, probably asleep), so both arms run
  on the M1 Max, as sp1a / sp1b did.
- **Set-up:** `git archive tilt2` (db3bffe, without mp4/gif) into `~/drone-ai-remote/dive` on the M1 Max; `.venv` is a symlink to
  `~/drone-ai-remote/pl3/.venv` (torch 2.15.0, MPS). Start checkpoints: `runs/dv1{a,b}/start.pt` = sp1e ckpt_00400 (md5
  caf8c74730ca8cef54bddbb994984340, the same here and there). The remote copy has no .git, so train.log prints an empty commit; the
  code is db3bffe and runs/<name>/src keeps a copy.
- **Arms** (both from sp1e 400, sp1c's fine-tune recipe: 4096 envs, 1200 iterations, lr decay from 600, std reset 0.12 -> final 0.1,
  --save-every 100, latency walk + jitter, dive ramped in over 300 iterations, pl3_shape + loop_shape + dive_shape):
  - **dv1a** (seed 71): sp1e's mix unchanged + dive_share 1.0 -> dive 15.6% of courses, split 32.7%, pl3 21%, same-gate loop 8.1%,
    plain 22.6%. Earlier elements keep exactly their shares; only plain courses give way.
  - **dv1b** (seed 72): dive_share 1.0 with split 0.45 and pl3 0.25 -> dive 24.1%, split 23.8%, pl3 17.9%, loop 8.1%, plain 26.1%. More
    dive practice, less split-S / pl3, plain courses held at sp1e's level.
  - Why not the suggested 0.4 / 0.6: shares are drawn in turn on the courses still free and a dive needs 4 spare columns, so 0.6 gives
    only 9.5% dive courses and 0.4 about 6%, for an element starting at 0%. The chain's lesson (keep plain courses in the mix) is why
    neither arm lets plain courses fall below ~23%.
  - Commands: runs/dv1a/cmd.sh, runs/dv1b/cmd.sh (copied to the same paths in ~/drone-ai-remote/dive). Launched 15:44 with
    `nohup /bin/bash runs/dv1X/cmd.sh > runs/dv1X/train.log 2>&1 &`. PIDs on the M1 Max: dv1a python 30786 (caffeinate 30789),
    dv1b python 30805 (caffeinate 30808). The initial 16k-layout banks took more than 18 minutes with both runs sharing the GPU.
- **Watchers:**
  - Studio: runs/dv1a/sync.sh and runs/dv1b/sync.sh (nohup, PIDs 94394 / 94398) rsync the remote run folders into
    runs/dv1X/remote/ every 20 min while `name dv1X` runs on the M1 Max, then copy once more and exit. Logs: runs/dv1X/sync.log.
  - M1 Max: runs/cmp/chain_dive.sh (copy in tilt2 runs/cmp_dive/chain_dive.sh; PID 30854 under caffeinate 30856) waits until no dv1
    train.py runs, then evaluates dv1a / dv1b ckpt_01200 on the dive, split, pl3 and loops sets (seeds 11 / 12) and gen_suite old_hard
    + gen2, all on the M1 Max; outputs results/{dive,split,pl3,loops}/eval_dive_cmp_m1max.jsonl (dive: eval_cmp_m1max.jsonl) and
    results/gen/dive_cmp_m1max_dv1X_01200.json; log runs/cmp/chain_dive.log.
- **Pass rule** when they finish (one machine, the M1 Max, seeds 11 / 12): old_hard and gen2 within 2 points of l1z (92.20 / 93.05,
  86.40 / 86.20); pl3 element >= 88%; split-S course success no more than ~3 points under sp1e (80.3 / 79.3); dive element good.
- 16:09 both iterating: dv1b began at ~16:04, dv1a at ~16:07, about 7 s per iteration each with the GPU shared (27-29k steps/s).
  Bank renewals every 150 iterations cost roughly 10-15 min each (sp1c: ~520 s on the M1 Pro alone). **ETA: training ends about
  20:45-21:30; chain_dive.sh evaluations finished about 22:00-22:30.** Afterwards: apply the pass rule, compare the arms per spacing,
  clips of the winner into media/dive/ (new file names), and hand it to the student step.

## 2026-12-23 16:25 AEDT - dive teacher clips on the M1 Pro (coordinator's request)

- The M1 Pro had its lid shut (hence the ssh timeouts); now awake, on battery at 80% (the owner has been asked to plug it in). All
  renders use `caffeinate -is` and only the M1 Pro's GPU.
- **Set-up:** `~/drone-ai-remote/dive_media` on the M1 Pro from `git archive db3bffe` (no mp4/gif), `.venv` symlinked to
  `~/drone-ai-remote/tilt2/.venv`, plus scripts/dive_media.py (new, not yet committed).
- **scripts/dive_media.py:** flies the dive test set (results/dive/dive.pt, seed 11) and writes real-time clips (chase view, FPV inset,
  map, HUD, numbered gates with LEDs) from 1.5 s before the dive's gate 1 to 1.5 s after gate 5 or the end of the flight. Three kinds:
  success with the median dive time (if any), the failure with the median gates passed, and the best attempt (furthest into the dive,
  quickest). It appends flights.jsonl / summary.jsonl, has --course for one given course, and --concat to join clips. It takes about
  8 min per checkpoint on the M1 Pro.
- **Test render = iteration 0** (sp1e 400, the common start): typical failure (course 2, MISSED_GATE at gate 2 of the dive) and best
  attempt (course 256, HIT_GATE). Contact sheet checked. They are in tilt2 media/dive_teacher_start/ and the main repo's
  media/dive_teacher/. (The first run wrote to /tmp on the M1 Pro by mistake; I moved the clips into ~/drone-ai-remote/dive_media and
  deleted the /tmp folder.)
- **Watcher** runs/dive_media/watch.sh (Studio, nohup, PID 95881, log runs/dive_media/watch.log, render output in
  runs/dive_media/render.log). When the dv1X sync brings ckpt_00300/600/900/1200 into runs/dv1X/remote/, it copies the checkpoint to
  the M1 Pro and renders there. It then rsyncs the clips back into tilt2 media/dive_teacher_dv1X/ (--ignore-existing), copies them
  with cp -n into the main repo's media/dive_teacher/, and rewrites media/dive_teacher/README.md (runs/dive_media/readme.py: per clip the
  run, iteration, kind, course, outcome, gates passed, dive gates passed, spacing and dive time, plus whole-set rates per checkpoint).
  Done markers: runs/dive_media/done_dv1X_IT. After both 1200s, the better run (dive element rate at 1200) is rendered on one course
  (its 1200 success, else its best attempt) at 300 / 600 / 900 / 1200, joined into progression_<run>_course<c>_it300-1200.mp4; then
  the watcher exits.
- **Expected:** iteration 300 at about 17:05; the sync copies within 20 min, then 2 x 8 min of rendering. **First clips land about
  17:15-17:45.** 1200s about 21:00-21:45; progression about 30-40 min after both.
- Scripted-pilot clips were already in tilt2 media/dive/ (0.6 and 2.0 m, real time and 0.25x); copied with cp -n into the main repo's
  media/dive/.

## 2026-12-23 16:55 AEDT - replay renderer drew flat (and tilted) gates upright: fixed, dive clips re-rendered

- **Bug** (the owner caught it; fixed by the coordinator in tilt2 dronerl/video.py): `_frames` copied only `_FIELDS` + long/moving
  fields into the course it renders, never `gate_pitch` / `gate_roll`, so every replay drew gates upright (yaw only). Training,
  checks, observations and scores were never affected (the course state has the pitch), and neither were Renderer-only stills or the
  student camera. Fix: `_TILT = ("gate_pitch", "gate_roll")` added to `extra` when the course has them; the empty-slot trimming already
  handled both fields.
- **Regression test** tests/test_dive.py::test_video_frames_draw_flat_gates_flat: one gate 6 m ahead of a level drone at its height,
  rendered through `_frames`. Orange pixels in the chase view: upright 756, flat 78. The assertion is flat < 0.3 x upright. It fails on
  the old video.py and passes with the fix. test_dive + test_render + test_tilt: 62 passed.
- **Affected media:**
  - every dive clip so far: the scripted-pilot set and the sp1e iteration-0 clips, all now re-rendered;
  - on tilt2, **media/tilted_gates/t2a_*.mp4** (tilt_media.py goes through write_replay). Its stills PNG uses Renderer directly and
    is correct. Not re-rendered (coordinator: report only).
  - Clips of tilted courses on other branches made with write_replay (ae21 tilted-gate work) will have the same fault.
  - split-S, pl3, same-gate loop, gate-pairs and gap clips: all their gates have pitch 0 and roll 0, so they are unaffected.
- **Moved:** tilt2 media/dive/*.mp4 (git mv) and the uncommitted media/dive_teacher_start/ into media/archive/dive_upright_render_bug/.
  The coordinator had already moved the main repo's copies into media/archive/dive_upright_render_bug_20261223/.
- **Re-rendered on the M1 Pro** (fixed video.py, md5 854235ff..., the same file on both machines; scripts/dive_pilot.py now has
  --suffix / --device):
  - media/dive/pilot_dive_spacing{0.6,2.0}m[_SLOWMO_0.25x]_fixed.mp4 (new names);
  - sp1e iteration-0 clips into media/dive_teacher_start/.
  - Stills at "Gates 3/7" and "4/7" (between the dive's gates 2 and 4) checked by eye before copying: the stacked gates lie flat
    under the drone, gate 1 and gate 5 upright. Then copied with cp -n into the main repo's media/dive/ and media/dive_teacher/.
- The iteration-300 teacher renders had not started when the fix reached the M1 Pro (16:35; the watcher's first render comes later),
  so every dv1a / dv1b clip uses the fixed file.

## 2026-12-23 17:10 AEDT - live RC flying on dive courses; "learn from my dives" prepared (not launched)
- **Bug:** courses.to_arrays / from_arrays (the course dicts of live flying and of v2 flight files) dropped gate_pitch / gate_roll, so
  LiveFlight's env, the FPV picture (fpv.py builds its state with from_arrays) and saved flights had every dive gate upright; live.nearest
  (the FPV culling) dropped them too. They also kept only 2 cylinder / 1 box slots per leg, which garbles generator-2 courses (the dive
  set has 5 / 2). Fixed: to_arrays adds gate_pitch / gate_roll when a gate is not upright (and leg_cyl / leg_box, obstacle motion,
  numbers: the radio branch's format of d59f5f6, so files load in both branches); from_arrays, read_file / write_file, flights v2
  (optional fields; older files load unchanged), make_env / observations (legs=), nearest() and DemoStarts (legs=) carry them.
  Upright courses are bit-identical (test). video.py not touched (fixed separately in 300be2f).
- **Pacing:** tilt2's fly.py still had the one-step-per-loop-pass bug the owner felt on 19 Dec ("everything speeds up"); ported
  live.Pacer from the radio branch (2328207). Not ported: props, camera offset, --twr / --hover-throttle / --realistic, --gen2.
- **fly.py:** `--course dive-practice` (dronerl/divecourses.practice: start, gate, dive with flat gates `--dive-spacing` apart, default
  2.0 m, exit gate 12 m on; no obstacles; nominal physics by default) and `--course dive` (results/dive/dive.pt, N/B next/previous,
  `--dive-first`; each course started `--dive-lead` 17 m before the dive's gate 1 on the course line, earlier gates dropped,
  obstacles within 3 m of the new start off; courses whose start is already within 22 m keep it). Flat gates are squares on the map.
  Kept flights: flights/dive_practice_<spacing>m/ and flights/dive/dive_cNNN/. `--pilot dive` = scripted DivePilot through the radio
  mapping (headless checks); `--screenshot-at S...`; `--present-ms`. Rewind / keep / discard unchanged.
- **Radio profile:** the radio worktree has no flights/radio.json (the owner never calibrated; his flights used the default AETR
  profile, BF rates 1.0/0.70/0 on all axes). Wrote that exact profile, taken from his last flight file, to tilt2 flights/radio.json.
  Camera: fly.py's default uptilt 30 deg (training camera 45); rates reach 667 deg/s roll/pitch at full stick, the quad's limit is
  688 (yaw clipped at 344 from 78 % stick), so a 90 deg pitch-down takes about 0.15 s at full stick.
- **Checks (headless only, SDL_VIDEODRIVER=dummy, no window):** practice course and dive-set course 1 flown by --pilot dive: both
  success, 100.0 steps/s, 0 backlogs; drawing 5.4 ms (99 fps) at 8 threads. Screenshots (runs/dvh/screens/): set1_0.2s.png shows the
  dive ahead with gate 1 upright and the three flat gates as horizontal frames under it; practice_5.4s.png from inside the dive
  shows the passed flat gates overhead as horizontal frames. Saved flights reload with pitch -pi/2 on gates 2-4 and replay bit for
  bit. First torch.compile of the tilted CPU renderer took 150-190 s; afterwards the on-disk cache makes it ~2 s (same --threads/--res).
- **Tests:** tests/test_fly_dive.py (11; hand values: -pi/2, coursegen joint/step distances, plane crossing of a falling drone, the
  top-bar contact height 3.96 + 0.17 m for the upright version, pinhole row extents of an upright vs flat frame, the Pacer at 60 Hz
  frames). Full suite: 422 passed.
- **Prepared, not launched:** runs/dvh_plan.md and runs/dvh/cmd.sh (fine-tune of the best dv1 checkpoint, 400 iterations; demo starts
  into the owner's dive states 10% of resets + BC 0.05 on dive samples only, fading by 300; control arm CONTROL=1). New train.py flags
  --demo-dive-weight and --bc-dive-only (default off), demostarts.dive_samples / dive_gate_columns, scripts/dive_flights.py (summary
  of kept dive flights; with --ckpt the policy's action agreement and demo-start dive completion). CPU smoke run with three
  scripted-pilot flights (64 envs, 2 iterations; runs/dvh_smoke deleted) ran through: 1422 dive states, BC on 1422 samples.
  sp1e 400 from those states: 23% complete the dive (64 episodes, CPU).

## 2026-12-23 17:50 AEDT - the owner's first dive flights; dvh1a (flights) / dvh1b (control) launched on the Studio
- **Flights** (tilt2 flights/dive/dive_c000/, 11 kept, all human, all on test-set course 0, flat spacing 0.6 m = the tightest; no
  flights/_discarded; the owner's fly.py, PID 99112, was still running at 17:35, so more may come). None succeeded; all are near-misses
  (`scripts/dive_flights.py`, reworked: dive gates passed, crash reason and time, usable samples after the doomed cut):
  - 8 flights passed gate 1 and all three flat gates (4 of 5 dive gates) and crashed on the way to gate 5: HIT_GATE 5 (gate 5's
    frame, 0.4-1.0 m high), HIT_GROUND 3; 3 flights crashed at the third flat gate (HIT_GATE, 3 of 5).
  - Crash 3.99-4.98 s into the flight, 0.26-0.57 s after gate 1. Speed at gate 1 7.9 m/s (median), fastest descent 8.4 m/s
    (5.9-10.6). At gate 5 they arrive 7-10 m/s downwards with 2-4 m/s forward: too fast to pull out within gate 5's 0.86 m
    (coursegen.dive_speed: about 6.5 m/s at thrust-to-weight 6). The dive has to be slower at the bottom or the pull-out start earlier.
- **Style (attitude from gate 1 - 0.8 s to the crash):** a continuous LEFT aileron roll through the whole dive, almost no pitch input.
  About 0.6 s before gate 1 the owner climbs gently (vz +3 m/s, 7-8 m/s forward) and starts rolling left; roll rate builds to
  250-450 deg/s (roll stick -0.3 to -0.6, pitch stick ~0, throttle mostly 5-25 %). He is knife-edge ~0.3 s before gate 1, inverted
  at gate 1 (thrust axis pointing down: inverted thrust plus gravity pull the drone down through the stack), knife-edge the other
  way at the flat gates and upright again near gate 5: 100-250 deg of roll between gate 1 - 0.4 s and the doomed cut. The camera
  keeps looking forward-down: with his 30 deg camera, gate 5 (the dive's exit) is within 40 deg of the camera axis 84 % of the
  time (median 21 deg; with the training 45 deg camera 61 %, median 31 deg), the next (flat, underneath) gate only 62 %, the
  horizontal course direction only 22 %. So the style is "keep looking at the exit gate", reached by rolling instead of pitching
  the nose down (a pitch-down dive would point the camera at the ground behind the gates).
- **Shaping chosen** (data agrees with view cost + BC, no hand-coded roll target): EnvCfg.k_view_dive (new, 0 = off, bit-identical):
  on dive legs, where k_view was switched off, a view cost with the same 40 deg cone toward the dive's exit gate 5. Plus BC 0.05
  toward his actions on dive samples (fading by 300) and demo starts into his dive states. Test: reward difference against a hand
  numpy computation of the cone cost (level = out of view, 120 deg nose-down = in view).
- **Doomed cut:** train.py --demo-doomed (demostarts.usable) drops each crashed flight's last 0.25 s for demo starts AND BC (BC
  used to keep them). Recoverability check: dv1a 400 flown from the owner's states 0.25 / 0.35 / 0.5 / 0.75 / 1.0 s before the crash
  completes the dive from 27 / 0 / 9 / 0 / 0 % of them; that teacher completes only 3 % of dives itself, so this says more about the
  teacher than about doom; kept the owner's 0.25 s. Usable: 4529 samples, of them 2333 dive samples (23.3 s; ~210 per flight).
  **Caveat:** one course and one spacing, 11 flights, no completed dive: below the plan's minimum (10 completed dives over 6+
  courses). Launched anyway at the owner's request; the BC term can only teach the roll entry and the flat-gate part, not the pull-out.
- **Start checkpoint** (Studio, dive set, seed 11, results/dive/eval_dvh_pick_studio.jsonl): dv1a ckpt_00400 element 3.2 % (gate 2
  48 %, gate 4 21 %), success 2.5 %; dv1b ckpt_00400 element 0.2 %. -> dv1a 400 (runs/dvh/dv1a_00400.pt), its mix (split 0.6, pl3 0.3).
- **Launched 17:42 on the Studio** (both nice 10, max-rss 20 GB, 4096 envs, 600 iterations, std reset 0.2 -> 0.1, lr decay from 300,
  k_view_dive 0.15 in both, seed 81, commit b02aa9f code; train.log says 9b5b171-dirty because the env change was committed a minute
  after launch, runs/<name>/src has the copy):
  - dvh1a, PID 110: runs/dvh1a/cmd.sh, + flights (runs/dvh1a/demos, frozen copy of the 11): demo starts 0.1, dive samples only,
    doomed 0.25, BC 0.05 dive-only fading by 300.
  - dvh1b, PID 111: runs/dvh1b/cmd.sh, CONTROL: same without flights.
  The owner's live sim shares this Mac's CPU (fly.py PID 99112); the Pacer keeps it real time and the runs are niced.
- **Watcher** runs/dvh/after.sh (PID 408, log runs/dvh/after.log): waits for PIDs 110/111; then on the Studio: dive set (dvh1a,
  dvh1b finals and dv1a 400, seeds 11/12, results/dive/eval_dvh_studio.jsonl), split, pl3 (results/{split,pl3}/eval_dvh_studio.jsonl),
  gen_suite old_hard + gen2 (results/gen/dvh_studio_*.json), owner-likeness (results/dive/owner_likeness_*.json); clips of both arms
  (dive_media.py: success / typical failure / best attempt with chase view + FPV inset) into media/dive_owner_style/, cp -n into the
  main repo's media/dive_owner_style/; then waits (until 23:45 at most) for dv1a/dv1b ckpt_01200 to sync and evaluates them on the
  same sets on the Studio for the comparison.
- Owner replay: scripts/flight_replay.py (new) rendered his flight 20261223-172651_hit_gate (4 of 5 dive gates, hit gate 5) into
  tilt2 media/dive_owner_style/owner_near_miss_dive_c000_172651_hit_gate.mp4 and a 0.25x slow-motion copy (chase view, FPV inset
  at his 30 deg camera, map, sticks).
- 17:54: both iterating (banks took ~10 min): ~3 s/iteration each with both on the GPU (67k steps/s each), rss 0.6 GB, GPU 3.5-4.5 GB.
  dvh1a demo episodes 0/41 successful so far (starts on the owner's line). **ETA:** training ends ~19:00-19:30 (plus bank renewals
  every 150 iterations); watcher evaluations ~20:30, clips ~21:00; the dv1 ckpt_01200 comparison when they sync (~22:00-23:45).

## 23 Dec 2026, 18:40-19:15 AEDT: inverted dives (dvi1a / dvi1b)

Owner: "it doesn't fly upside down while doing the dive. it just spins before diving."
- **dvh results first** (Studio, dive set, seeds 11/12, results/dive/eval_dvh_studio.jsonl): dive element rate dvh1b (control, no
  flights) 83.4 / 84.7 %, dvh1a (owner's flights) 77.7 / 77.8 %; dv1a ckpt_00600 65.4 % (seed 11, results/dive/eval_dvi_pick_studio.jsonl).
  The flights did not help the element rate.
- **Measured** with scripts/dive_attitude.py (new; dive set seed 11, flights that pass the dive's gate 1; results/dive/attitude_studio.jsonl,
  plot media/dive_inverted/before_attitude_profile.png):

  | pilot | flights | inverted share, gate 1 -> gate 4 | mostly inverted | median up (bz.z) | roll in the 1 s before gate 1 (abs / net) | full roll >300 deg before gate 1 |
  |---|---|---|---|---|---|---|
  | owner (11 flights) | 11 | 82 % | 82 % | -0.43 | 149 / -149 deg (one smooth left roll) | 0 % |
  | dv1a 400 | 442 | 36 % | 10 % | +0.13 | 212 / -32 deg | 11 % |
  | dv1a 600 | 446 | 41 % | 16 % | +0.09 | 219 / -64 deg | 13 % |
  | dvh1a 600 | 454 | 50 % | 49 % | +0.01 | 207 / -68 deg | 9 % |
  | dvh1b 600 | 467 | 53 % | 54 % | -0.01 | 227 / -79 deg | 14 % |

  Profiles: the owner is upside down from ~0.3 s before gate 1 to ~0.25 s after it (median bz.z -0.7, bank ~165 deg at gate 1), then
  rolls upright for gate 5. Every teacher is UPRIGHT at gate 1 (bz.z +0.7 to +0.9 at -0.1 s: it pitches nose-down over the top),
  wobbles in roll before it (~210 deg of roll back and forth, net only 30-80 deg), goes knife-edge (bank ~90 deg) through the flat
  gates and is inverted only late, around gate 4 -> 5 (0.5-0.75 s after gate 1). Stills: media/dive_inverted/before_dv1a_it600_course398_t2.30s.png
  and _t2.90s.png (it climbs and brakes over gate 1, flips over nose-first, then rolls). So: never inverted where the owner is, and
  the "spin" is the pitch-over + roll wobble around gate 1 (a full net roll in only ~10-14 % of flights).
- **Added** (dronerl/env.py, off by default, bit-identical): `k_invert_dive` = reward k * clamp(-(body z . world z), 0, 1) per step
  while the next gate is the dive's gate 1 within `invert_from` (2 m) of its centre or a flat gate; nothing on the leg to gate 5 (room
  to roll upright for the pull-out, as the owner does). `k_spin_dive` = cost per radian of body roll while the net roll accumulated
  since `spin_from` (4 m) before gate 1 exceeds 180 deg (before gate 1) or 360 deg (after it, so a roll may be completed in either
  direction), up to gate 5; reset outside the window. tests/test_dive_attitude.py (9, hand numpy): inverted = full reward, upright /
  knife edge = 0, 135 deg scales as cos 45, outside the window (far from gate 1, leg to gate 5, ordinary gate) = 0, upright course
  unchanged, spin cost only past the limits, both directions, reset outside. Full suite 432 passed. Commit ed93638.
- **Launched 19:04 on the Studio** from dvh1b 600 (best element rate), seed 91, 4096 envs, 600 iterations, save-every 100, std reset
  0.2 -> 0.1, lr decay from 300, nice 10, max-rss 20 GB; dvh mix + k_view_dive 0.15 + k_invert_dive 0.1 + k_spin_dive 0.5:
  - dvi1a, PID 4220 (caffeinate 4226): runs/dvi1a/cmd.sh, + owner's 11 flights (frozen runs/dvi1a/demos; demo starts 0.1 dive-only,
    doomed 0.25, BC 0.05 fading by 300);
  - dvi1b, PID 4221 (caffeinate 4225): runs/dvi1b/cmd.sh, no flights.
  train.log says 231fd46-dirty: the env change was committed (ed93638) a few minutes after launch; runs/<name>/src has the copy.
- **Watcher** runs/dvi/after.sh (PID 4245, log runs/dvi/after.log): at each arm's ckpt_00300 the attitude metric + dive_media clips
  into media/dive_inverted/ (cp -n to main); after both finish: attitude (+ plot after_attitude_profile_dvi1_600.png), dive, split,
  pl3 sets (seeds 11/12, results/{dive,split,pl3}/eval_dvi_studio.jsonl), gen_suite old_hard + gen2 (results/gen/dvi_studio_*.json),
  final clips, cp -n. runs/dvh/after.sh keeps going (clips into media/dive_owner_style, then the dv1 01200 comparison).
- 19:20: both iterating (banks ~10 min), ~5.5 s/iteration each, rss 0.6 GB. ETA: ckpt_00300 ~19:45, first clips (iteration 300) in media/dive_inverted/ ~20:00-20:15; training ends ~20:20-20:40; final evals ~21:15, final clips ~21:45.

## 23 Dec 2026 ~21:05 AEDT: dv1a / dv1b finished; pass-rule comparison (M1 Max, seeds 11 / 12)

- Both trainers exited 20:35 on the M1 Max after 1200 iterations. Training EVAL (seed 777): dv1a 74.1%, dv1b 72.3%.
- The chain (`runs/cmp/chain_dive.sh` on the M1 Max) finished 20:51. Results copied to `results/dive/eval_cmp_m1max.jsonl`,
  `results/{split,pl3,loops}/eval_dive_cmp_m1max.jsonl` and `results/gen/dive_cmp_m1max_dv1{a,b}_01200.json`.

| ckpt_01200 | dive success | dive element | split-S success | pl3 element | same-gate loop | old_hard | gen2 |
|---|---|---|---|---|---|---|---|
| dv1a | 75.6 / 79.7 | 84.5 / 86.7 | 80.5 / 77.5 | 95.5 / 96.2 | 96.0 / 95.2 | 90.65 / 91.45 | 83.95 / 83.70 |
| dv1b | 79.1 / 76.4 | 86.3 / 83.2 | 76.6 / 77.5 | 93.1 / 94.6 | 93.4 / 93.0 | 88.35 / 89.35 | 84.10 / 82.25 |
| reference | sp1e 0 / 0 | sp1e 0 / 0 | sp1e 80.3 / 79.3 | rule >= 88 | sp1e 94 | l1z 92.20 / 93.05 | l1z 86.40 / 86.20 |

- **Neither passes strictly.**
  - dv1a: old_hard -1.55 / -1.60 (passes), but gen2 -2.45 / -2.50 (fails by ~0.5 point). pl3, split-S (+0.2 / -1.8) and the loop pass.
    The dive element went from 0% to 85-87%.
  - dv1b: fails old_hard (-3.85 / -3.70) and gen2 (-2.3 / -3.95); split-S -3.7 / -1.8 is borderline.
- The dive element is about equal between the arms (two-seed mean: dv1a 85.6%, dv1b 84.8%).
  - By spacing (dv1a / dv1b, element rate): 0.6 m 90.8 / 90.4%; 0.6-1.3 m 88.6 / 90.0%; 1.3-2.0 m 78.9 / 75.6%. Wide spacings are the hardest.
  - Element failures are mostly HIT_GATE, at gate 4 (the last flat gate, entering the pull-out) and at gate 2 (the joint).
- **dv1a is the better run.** It is the base for a consolidation run (low lr, larger old/gen2 share, as sp1c -> sp1e), which should
  recover ~0.5-1 point of gen2. Not launched: it needs the coordinator's go.
- Media: watch.sh (Studio PID 95881) was stopped at 21:00, after the dv1b 1200 render had started on the M1 Pro (that render continues).
  It would have picked the progression run by seed 11 alone (dv1b). It was replaced by `runs/dive_media/watch2.sh`, which:
  - waits for the dv1b render and copies it back;
  - renders the dv1a progression (its iteration-1200 success course at 300 / 600 / 900 / 1200) on the M1 Pro and joins it;
  - copies everything with `cp -n` to the main `media/dive_teacher/` and rewrites the README.
- Also found: watch.sh copied with `--ignore-existing`, so `flights.jsonl` / `summary.jsonl` stopped updating after iteration 300
  and the README table showed only iteration 300. `runs/dive_media/readme_sync.sh` re-copies the jsonl files every 2 min until the
  progression is done. The README now lists 600 / 900 / 1200.

## 23 Dec 2026, 20:55-21:30 AEDT: dvi1 results (not fixed) and round 2 (dvi2a / dvi2b)

- **dvi1 results** (Studio, seeds 11/12; element rates in %):

  | ckpt | dive el. | split el. | pl3 el. | old_hard | gen2 | inverted g1->g4 | roll 1 s before g1 |
  |---|---|---|---|---|---|---|---|
  | dvh1b 600 (start) | 83.4 / 84.7 | 96.5 / 96.5 | 92.5 / 94.7 | 89.3 / 89.8 | 82.4 / 81.5 | 53 % | 227 deg |
  | dvi1a 600 (+flights) | 79.7 / 79.4 | 97.6 / 95.8 | 89.5 / 94.4 | 91.1 / 90.2 | 83.0 / 82.3 | 54 % | 229 deg |
  | dvi1b 600 | 79.7 / 76.6 | 97.1 / 95.6 | 94.4 / 95.8 | 88.2 / 88.5 | 81.7 / 81.2 | 59 % | 223 deg |
  | dv1a 1200 (M1 Max final) | 85.1 / 86.5 | 97.9 / 98.2 | 95.5 / 96.7 | 90.8 / 91.5 | 83.7 / 83.8 | - | - |

  Not fixed: still on its side (bank ~90 deg) through gates 1-3, upside down only briefly near gate 4. Still
  media/dive_inverted/dvi1b_it0600_course0_gate2to3.png (bank 95, nose 51 deg down, "on its side").
  Why too weak: k_invert 0.1/step is already 10/s while fully inverted (progress is ~20/s at 20 m/s), but the window is only ~0.3 s,
  and a policy that reaches gate 1 at 20 m/s upright never visits inverted states there; the spin term never fired (in the 4 m window
  the teachers' net roll stays < 180 deg; their rocking is spread over the ~20 m before gate 1).
- **Added** (dronerl/env.py, off by default): `k_osc_dive` = cost per radian of roll while the total |roll| (back and forth) since
  spin_from before gate 1 exceeds osc_free (180 deg), until gate 1; `dive_start` = share of resets on dive courses that start 1-1.5 m
  before gate 1 rolled over (bank 120-180 deg either way, nose 15-35 deg down, 6-10 m/s along the pass direction tipped 5-15 deg down,
  0-0.4 m above the centre, +-0.3 m lateral). Ranges from the owner's flights at 1-1.5 m before gate 1 (bank 105-155, nose ~30 deg
  down, 7-9 m/s, sinking 1-2 m/s); synthetic on every dive course because his 11 flights are all one course. Tests: 3 more in
  tests/test_dive_attitude.py (hand values; dive_start state bounds from the rotation matrix, off / upright courses bit-identical).
  Full suite 435 passed. Commit 9505673.
- **Reward check** (scripts/dive_reward_check.py, dvh1b 600, dive set seed 11, results/dive/reward_check_dvi2_studio.jsonl), with
  k_invert 0.5, invert_from 3, k_osc 2, spin_from 12, k_spin 0.5, r_crash 30: return 139.6 per episode, gate bonus 82.5, invert
  +8.9 (max 15.4), osc cost 0.41 (max 4.6), spin cost 0.001. From inverted starts: success 5 %, 83/512 crash before gate 1, 293 pass
  gate 1 and then crash (the teacher cannot continue down from inverted: what the run has to learn); invert +5.6 (max 20.9).
  k_invert 1.0/step (the "10x") was rejected: 100/s for up to ~0.7 s of falling inverted near gate 1 would outweigh the crash
  penalty 30 (a dive-and-crash hack); 0.5 keeps the best case below a crash plus the lost gates.
- **Launched 21:06 on the Studio** from dvh1b 600, seed 92, 600 iterations, save-every 100, nice 10, old_share 0.55 (dvi1 0.5), no
  owner flights, k_view_dive 0.15, k_invert_dive 0.5, invert_from 3, k_osc_dive 2, k_spin_dive 0.5, spin_from 12:
  - dvi2a, PID 9547: runs/dvi2a/cmd.sh, shaping only;
  - dvi2b, PID 9548: runs/dvi2b/cmd.sh, + dive_start 0.3.
- **Watcher** runs/dvi2/after.sh (PID 10281, log runs/dvi2/after.log): at each ckpt_00300 attitude + clips + stills
  (scripts/dive_stills.py: chase view + FPV inset with an attitude caption at gate 2 and between gates 2 and 3, a 0.6 m and a >= 1.3 m
  dive) into media/dive_inverted/ (cp -n to main); after both finish: attitude of dvi2a/dvi2b/dvh1b/owner (plot
  after_attitude_profile_dvi2_600.png), dive, split, pl3 (seeds 11/12, results/*/eval_dvi2_studio.jsonl), gen_suite
  (results/gen/dvi2_studio_*.json), final clips + stills. Stills take ~4 min each here (eager renderer while two runs train).

## 23 Dec 2026 21:39 AEDT: consolidation dv1c launched (M1 Max), the owner's go

- **From** dv1a ckpt_01200 (`runs/dv1c/start.pt` on the M1 Max, md5 f4b14e919a6c08ac4fce1d214366fcd0). Code is the same remote copy dv1a
  trained with (`~/drone-ai-remote/dive`, db3bffe).
- **Recipe** as sp1c -> sp1e: lr_max 2e-4 decaying from iteration 100, std reset 0.1 and final 0.1, 400 iterations, 4096 envs,
  --save-every 100, seed 73, latency walk + jitter, dive_shape / pl3_shape / loop_shape on, no ramp. Command: `runs/dv1c/cmd.sh`.
- **Mix:** old_share 0.6, split 0.45, pl3 0.22, loop 0.08, dive 0.5. Measured on 1024 courses on CPU, scratch script, dv1a's mix
  re-measured the same way for comparison:

  | mix | plain | split-S | pl3 | dive | same-gate loop |
  |---|---|---|---|---|---|
  | dv1a | 19.6 | 34.0 | 21.4 | 16.7 | 8.3 |
  | dv1c | 35.5 | 29.8 | 15.2 | 12.8 | 6.6 |

  Rejected candidates:
  - split 0.35 / pl3 0.2 / dive 0.7 gave plain 33.2 but cut split-S to 24.8;
  - lower element shares with old_share 0.5 left plain at 25-28.
- **PIDs on the M1 Max:** train python 32665 (caffeinate 32668); eval chain `runs/dv1c/chain.sh` 32685 (caffeinate 32687, log
  `runs/dv1c/chain.log`). When dv1c ends, the chain evaluates ckpt_00400, plus 00300 / 00200 as fallbacks, with the same scripts as
  the dv1a/dv1b comparison:
  - dive, split, pl3 and loops sets, seeds 11 / 12;
  - gen_suite old_hard + gen2;
  - outputs `results/{dive,split,pl3,loops}/eval_dv1c_m1max.jsonl` and `results/gen/dv1c_m1max_dv1c_00X00.json`.
- **Studio:** `runs/dv1c/sync.sh` (PID 11126) copies the run folder into `runs/dv1c/remote/` every 20 min. A background watcher waits
  for "CHAIN DONE".
- 21:53: iterating at ~5.1 s/iteration after a ~12 min initial bank (iteration 30: training success 0.72, std 0.15, lr 2e-4).
  ETA: training ends ~22:50 (two bank renewals included); the chain's evaluations finish ~23:45.

## 23 Dec 2026, ~23:00 AEDT: dvi2 results (better, still not the owner's line)

Studio, seeds 11/12 (element rates %); attitude on the dive set seed 11 (results/dive/attitude_studio.jsonl, plot
media/dive_inverted/after_attitude_profile_dvi2_600.png):

| ckpt | dive el. | split el. | pl3 el. | old_hard | gen2 | inverted g1->g4 | mostly inverted | roll 1 s before g1 | full roll before g1 |
|---|---|---|---|---|---|---|---|---|---|
| owner | - | - | - | - | - | 82 % | 82 % | 149 deg | 0 % |
| dvh1b 600 (start) | 83.4 / 84.7 | 96.5 / 96.5 | 92.5 / 94.7 | 89.3 / 89.8 | 82.4 / 81.5 | 53 % | 54 % | 227 deg | 14 % |
| dvi2a 600 (shaping) | 85.3 / 86.8 | 96.1 / 96.0 | 92.7 / 94.3 | 89.6 / 89.1 | 83.0 / 82.7 | 67 % | 93 % | 191 deg | 6 % |
| dvi2b 600 (+inverted starts) | 80.9 / 81.0 | 95.7 / 97.1 | 95.0 / 94.6 | 89.5 / 89.8 | 81.3 / 80.8 | 65 % | 87 % | 195 deg | 8 % |

- dvi2a is the best dive teacher so far (element +2 points over dvh1b, everything else held) and is upside down in 93 % of dives, but
  only from ~0.3 s after gate 1 (through the flat gates, median bz.z -0.85 at 0.5 s); it is still UPRIGHT at gate 1 (+0.8 at -0.1 s,
  pitches over the top, on its side at 0-0.25 s). The owner is upside down at gate 1 and upright again by gate 5. The rocking before
  gate 1 fell (191 vs 227 deg, full rolls 6 vs 14 %).
- The inverted starts (dvi2b) did not help: no better attitude, 5 points lower dive element rate.
- Stills: media/dive_inverted/dvi2{a,b}_it{0300,0600}_course*_gate2*.png (captioned with bank / nose / upright-side-upside down).
- 22:56: dvi2 watcher ALL DONE (final clips + stills in media/dive_inverted/, cp -n to main). Owner changed focus: no more dive rounds; Studio left free for fs1*.

## 23 Dec 2026, 22:35-23:20 AEDT: overnight speed programme (fs*), phase 1 launched

Owner's goal: "a super fast drone on long tracks, which can do a powerloop and split s super quickly", lots of obstacles, fastest
drone rewarded heavily. Teacher only (PPO, privileged state); no distillation tonight.
- **Both elements on one course** (dronerl/coursegen.add_split, TrackCfg.split_pl3 / split_room; off = bit-identical): before, a course
  with a three-gate loop never got a split-S. With split_pl3 the split-S may go on such a course with U none of x, x+1, x+2 nor the
  gate before x; a loop after U turns rigidly with the course. split_room draws one gate fewer so the lower gate always fits
  (with pl3_room and max_gates 15: 3-12 base gates + 3 element gates).
- **Test set results/fast/fast.pt** (scripts/fast_eval.py --make-testset; never overwritten): 1024 courses, CPU, seed 2031, gen 1,
  5+2 slots per leg, density normal 25 % / dense 75 % (35.1 obstacles per course), every course with BOTH a pl3 and a split-S,
  7-15 gates (mean 11.3), split-S before the loop on 316, after on 708. fast_eval.py reports success, s per gate, lap, average /
  top speed (successful flights), crash reasons, and per element: completion rate and time (x -> x+2, U -> L; also the span
  gate before -> gate after), mean / median. Also runs on results/split/split.pt and results/pl3/pl3.pt.
  - sp1e ckpt_00400 (Studio, seed 11): success 67.9 %, s/gate 0.834, avg speed 14.6 m/s, top 24.1; pl3 element 97.3 % in
    1.39 s (span 3.13 s), split-S 97.3 % in 0.89 s (span 2.67 s); crashes mostly obstacles (HIT_CYLINDER 138, HIT_GATE 117, HIT_BOX 46).
- **Speed terms** (dronerl/env.py, off by default, bit-identical; tests/test_fast.py, 7 tests with hand values; full suite 442 passed):
  - `r_gate_fast` / `gate_tau`: extra reward r * exp(-t / tau) on every gate pass, t = seconds since the previous pass (or the start);
    `priv_leg_time`: that time as an extra critic column (graft: zero column).
  - `k_fast` / `fast_vref` / `fast_vcap`: extra k * progress * min(speed, cap) / vref per step (signed, so moving away costs at the
    same rate; nothing on the recovery after the last gate). Does not telescope: a leg of length L at speed v earns k L v / vref.
  - train.py `--success-floor`: selection evals below it score 1 lower (with --lap-weight 0.5: fastest checkpoint above the floor).
  - Not changed: r_crash 30, the success rule, the 0.5 s stop rule.
- **Reward check** (scripts/fast_reward_check.py, sp1e 400 on the training mix, 1024 episodes, seed 11; identical flights, only the
  reward differs): success 68.6 %, s/gate 0.829, base return 155 (21.2 per gate on successful flights); r_gate_fast 20 / tau 1 adds
  70 per episode (8.9 per gate), k_fast 1 / vref 20 adds 83 (10.1 per gate). Marginal: 0.1 s/gate faster is worth ~0.9 per gate in
  both, ~9x the r_time pressure; a crash still costs 30 plus every later gate (now ~30-40 each).
- **Base: dv1c ckpt_00400** (passes the chain rule; M1 Max, seeds 11/12): old_hard 93.15 / 93.40 (l1z 92.20 / 93.05), gen2 85.15 / 85.75
  (l1z 86.40 / 86.20, within 2), pl3 element 95.7 / 95.0, same-gate loop 94.8 / 94.8, split-S success 77.5 / 77.9 (element 96.1 /
  96.7), dive element 86.4 / 86.9; old_hard s/gate 0.80. md5 7930267ab99deae65b1e7d07f9494fe0, copied to runs/fs_base/dv1c_00400.pt.
- **Mix** (runs/fs1/train_arm.sh; 1024 CPU courses): plain 19.7 %, pl3 + split-S together 20.3 %, pl3 only 26.0 %, split-S only 28.2 %,
  dive ~3-4 %, same-gate loop 3.0 %; 35.6 obstacles per course (gen-1 density classes 5/15/30/50 %, old_share 0.45, gap 0.15, tilt 0.2).
  1200 iterations, 4096 envs, reset std 0.2, lr_max 3e-4 decaying from 900, final std 0.12, save every 100, lap-weight 0.5,
  success floor 0.6, base flags as dv1c (pl3/loop/dive shaping, route_obs 6, k_xt 0.05, mid starts, latency walk + jitter).
- **Phase 1 arms, launched 23:15-23:20 from dv1c 400:**

  | run | machine | speed terms | seed |
  |---|---|---|---|
  | fs1a | Studio (PID 16857) | A: r_gate_fast 20, tau 1.0, r_time 0.02, priv_leg_time | 101 |
  | fs1b | M1 Max (~/drone-ai-remote/fast, PID 33384) | B: k_fast 1.0, vref 20 | 102 |
  | fs1c | Runpod pod | A + B: r_gate_fast 20, tau 1, r_time 0.02, priv_leg_time, k_fast 1.0 | 103 |
  | fs1d | Runpod pod | A strong: r_gate_fast 40, tau 0.8, r_time 0.03, priv_leg_time | 104 |
  | fs1e | Runpod pod | B strong: k_fast 2.0 | 105 |

  fs1b shares the M1 Max with dv1c's eval chain until ~23:45 (not stopped).
- **Runpod** (owner's authorisation via the coordinator; balance $5.29 at 22:40, ~$4 of GPU time allowed): luasy9rev4ung9 could not
  start (its host's GPU is taken: "not enough free GPUs on the host machine"); no RTX 5090 in stock (community or secure). Created pod
  **t77fsl864yksf3** (drone-fast, RTX 6000 Ada 48 GB, 16 vCPU, secure, US-WA-1, $1.09/h, image runpod/pytorch:3.1.1-cu1320-torch2150,
  torch 2.15.0+cu132 preinstalled), **stopAt 2026-12-23T15:20Z (02:20 AEDT)**: at most ~3.4 h = ~$3.70. Code: git archive 3a88977 in
  /workspace/drone-ai; runs/pod_run.sh runs the three arms and writes runs/ALL_DONE. runs/fs1/sync.sh (Studio) copies the pod and
  M1 Max runs into tilt2/runs/<name>/ every 5 min (log runs/fs1/sync.log).
- M1 Pro (charless-MacBook-Pro.local / 192.168.0.163) does not answer ssh since 22:35 (asleep?); videos will go to the Studio if it stays away.

## 23 Dec 2026 23:30 AEDT: dv1c results. **dv1c ckpt_00400 passes the chain rule strictly** (M1 Max, seeds 11 / 12)

- Training finished ~22:55. The chain finished 23:24. Results:
  - `results/{dive,split,pl3,loops}/eval_dv1c_m1max.jsonl`
  - `results/gen/dv1c_m1max_dv1c_00{200,300,400}.json`
  - Checkpoints copied to `runs/dv1c/remote/`.

| checkpoint | dive success | dive element | split-S success | pl3 element | same-gate loop | old_hard | gen2 |
|---|---|---|---|---|---|---|---|
| dv1c 400 | 80.1 / 80.9 | 86.4 / 86.9 | 77.5 / 77.9 | 95.7 / 95.0 | 94.8 / 94.8 | 93.15 / 93.40 | 85.15 / 85.75 |
| dv1c 300 | 72.7 / 77.9 | 81.5 / 84.3 | 77.0 / 78.3 | 95.6 / 96.1 | 93.8 / 91.7 | 93.20 / 92.75 | 83.25 / 83.50 |
| dv1c 200 | 76.6 / 78.3 | 84.2 / 85.0 | 76.6 / 77.3 | 92.5 / 94.3 | 93.4 / 95.4 | 88.85 / 90.55 | 81.90 / 81.75 |
| dv1a 1200 | 75.6 / 79.7 | 84.5 / 86.7 | 80.5 / 77.5 | 95.5 / 96.2 | 96.0 / 95.2 | 90.65 / 91.45 | 83.95 / 83.70 |
| reference | sp1e 0 / 0 | sp1e 0 / 0 | sp1e 80.3 / 79.3 | rule >= 88 | sp1e 94 | l1z 92.20 / 93.05 | l1z 86.40 / 86.20 |

- **dv1c 400 against the rule:**
  - old_hard +0.95 / +0.35 against l1z;
  - gen2 -1.25 / -0.45;
  - pl3 element 95-96%;
  - split-S -2.8 / -1.4 against sp1e (inside ~3);
  - same-gate loop 95%;
  - dive element 86-87%, and dive success went up as well (80-81%).
  - By spacing: 0.6 m 92 / 93%, 0.6-1.3 m 90 / 95%, 1.3-2.0 m 79 / 76%. The widest dives are still the weak part.
  - It is the proposed new chain base: tilt2 `runs/dv1c/remote/ckpt_00400.pt`, M1 Max copy `~/drone-ai-remote/dive/runs/dv1c/ckpt_00400.pt`.
  - Checkpoints 200 and 300 fail on gen2. The gain came late, as the lr decayed.
- **Media:** the dv1a progression clip `progression_dv1a_course404_it300-1200.mp4` was done 21:23 and is in the main `media/dive_teacher/`.
  watch2.sh and readme_sync.sh have exited.
- 23:40: **Driver** runs/fs1/driver.sh (Studio, PID 18472, log runs/fs1/driver.log) runs the stages p1wait -> p1eval -> p2 -> p2eval ->
  videos (one file each, read when it starts; a stage's .done marker skips it on a rerun):
  - p1wait: fs1a (PID 16857), then base + fs1a evaluations, then waits for fs1b (M1 Max) and the pod (ALL_DONE), at most until 02:35.
  - p1eval (all on the Studio): fast set seed 11 for ckpts 300/600/900 and the latest of every arm; the last two ckpts of each arm on
    seeds 11+12 are the candidates; scripts/fast_pick.py ranks the candidates within 5 points of the base's fast-set success by fast-set
    s/gate, gen_suite old_hard+gen2 on the top 3, winner = fastest with old_hard also within 5 points (runs/fs1/pick1.json, W1/ARM1).
  - p2: from the winner, fs2a (Studio, consolidation: 800 it, lr_max 2e-4 decaying from 100, reset std 0.12 -> final 0.08, old_share
    0.5, the winner's speed terms) and fs2b (M1 Max, push: r_gate_fast / k_fast x1.5, r_time +0.01; 800 it, decay from 400, std 0.15 -> 0.1).
  - p2eval: ckpts 200/400/600/800 of both + the winner, same rule (pick2.json, runs/fs1/FINAL, final.pt).
  - videos: scripts/fast_media.py (new): per course (largest lap gain, median gain, largest gain with the split-S before the loop) the
    final drone in real time, the element section at 0.25x, and a side-by-side with dv1c 400 (same course and seed, HUD time/speed);
    media/fast_long/ + README (scripts/fast_readme.py), cp -n into the main repo. Tested on sp1e vs dv1c (scratchpad; ~14 min per course
    while fs1a trained).
  - runs/fs1/pod_stop.sh stops the pod (runpodctl inside it) once ALL_DONE has been copied back.
- Early training (expected pattern, as in dvi2a): with the std reset to 0.2 and no cap until the decay at 900, std rises to ~0.3 and
  fs1a's selection eval (training mix, seed 777) fell 67.9 -> 63.2 -> 57.8 % at iterations 100-300 (s/gate 0.80); earlier runs
  recovered once lr and std decayed, so the late checkpoints (1100/1200) are the candidates.

## 24 Dec 2026 00:40 AEDT: fs1a done (Studio); fs1f launched on the idle Studio

- fs1a selection evals (training mix, seed 777): success 67.9 at 100, down to 48.9 at 900 (std ~0.3), back to 68.7 / 71.2 at
  1100 / 1200 after the lr / std decay; s/gate 0.80 -> 0.78-0.79.
- Fast set (Studio, seed 11; base dv1c 400 seeds 11 / 12):

  | ckpt | success % | s/gate | avg speed m/s | pl3 rate / time s | split-S rate / time s |
  |---|---|---|---|---|---|
  | dv1c 400 (base) | 67.0 / 70.9 | 0.819 / 0.826 | 14.6 | 96.0 / 1.31 | 97.2 / 0.82 |
  | fs1a 600 | 54.4 | 0.808 | 14.4 | 94.7 / 1.19 | 93.9 / 0.75 |
  | fs1a 900 | 44.8 | 0.799 | 14.5 | 87.3 / 1.11 | 89.9 / 0.78 |
  | fs1a 1200 | 66.8 | 0.796 | 14.7 | 96.9 / 1.14 | 97.9 / 0.74 |

  fs1a 1200 keeps the base's success and is faster: s/gate -2.8 %, pl3 -13 %, split-S -10 %.
- 00:38: **fs1f** (Studio, PID 24545) continues fs1a ckpt_01200 with a stronger arm A (r_gate_fast 30, r_time 0.03), 600 iterations,
  lr_max 2e-4 decaying from 300, std 0.15 -> 0.1, seed 106. It joins the phase-1 candidates; p1eval waits for it.
- Pod at iteration ~740 (00:34), ETA ~01:40; fs1b (M1 Max) at ~400, ETA ~02:30.

## 24 Dec 2026 01:35 AEDT: pod runs fs1c/d/e done, pod stopped

- fs1c / fs1d / fs1e reached 1200 at ~01:25; runs/fs1/pod_stop.sh copied them back (ckpt_00100 .. 01200, metrics, pod_train.log)
  and stopped the pod at 01:30:30 with runpodctl inside it; get-pod: EXITED (verified 01:36). Balance read $2.43 (from $5.29 at 22:40):
  this pod cost ~$2.8 (11:57-14:30 UTC at $1.09/h, plus storage). The 20 GB /workspace volume stays (small storage cost).
- Selection evals (training mix, seed 777), iterations 1000 / 1100 / 1200: fs1c (A+B) 60.2 / 65.5 / 70.2 %, s/gate 0.781 / 0.777 / 0.783;
  fs1d (A strong) 61.0 / 63.7 / 69.3 %, 0.771 / 0.775 / 0.778; fs1e (B strong) 58.2 / 63.3 / 69.2 %, 0.797 / 0.792 / 0.796.
  fs1f (fs1a pushed) at 300-500: 62.3 / 66.5 / 73.0 %, 0.777-0.778. For comparison fs1a 1200: 71.2 %, 0.789.
  Arm B (k_fast) alone does not make the drone faster per gate; the gate-time bonus (arm A) does.

## 24 Dec 2026 02:41-03:00 AEDT: phase 1 result, phase 2 launched

Phase 1 (Studio, fast set seeds 11/12 for candidates, seed 11 for the curve; results/fast/eval_fs_studio.jsonl, results/gen/fs_studio_*.json,
runs/fs1/pick1.json). Fast set: success % / s per gate / pl3 time s / split-S time s:

| ckpt | 300 | 600 | 900 | 1100 | 1200 |
|---|---|---|---|---|---|
| fs1a (A) | 53.2 / .803 / 1.20 / .77 | 54.4 / .808 / 1.19 / .75 | 44.8 / .799 / 1.11 / .78 | 61.2 / .789 / 1.12 / .75 | 68.3 / .797 / 1.15 / .74 |
| fs1b (B) | 52.0 / .817 / 1.27 / .84 | 62.5 / .809 / 1.29 / .84 | 59.5 / .817 / 1.30 / .88 | 63.5 / .809 / 1.31 / .85 | 68.3 / .809 / 1.31 / .85 |
| fs1c (A+B) | 58.3 / .802 / 1.29 / .84 | 51.4 / .802 / 1.24 / .80 | 53.7 / .802 / 1.28 / .80 | 62.6 / .798 / 1.26 / .81 | 66.3 / .799 / 1.24 / .80 |
| fs1d (A strong) | 54.6 / .803 / 1.15 / .72 | 53.0 / .795 / 1.18 / .74 | 48.5 / .799 / 1.13 / .72 | 56.6 / .793 / 1.13 / .72 | 64.8 / .794 / 1.13 / .73 |
| fs1e (B strong) | 58.1 / .816 / 1.32 / .86 | 63.5 / .817 / 1.35 / .85 | 51.8 / .815 / 1.37 / .86 | 62.8 / .817 / 1.39 / .92 | 69.3 / .822 / 1.39 / .91 |
| fs1f (fs1a 1200 + A 30) | 64.2 / .783 / 1.13 / .74 (it 300) | 65.6 / .785 / 1.10 / .72 (it 500) | 69.2 / .787 / 1.12 / .72 (it 600) | | |
| dv1c 400 base | 68.9 / .822 / 1.31 / .83 | | | | |

- old_hard / gen2 (2000 episodes, seeds 11/12): base 93.15 / 93.3, 85.05 / 85.7; fs1f 600 89.7 / 89.7, 85.65 / 84.85; fs1f 500 87.3 / 87.95;
  fs1d 1200 88.7 / 88.55, 83.0 / 81.65.
- **Winner fs1f ckpt_00600**: fast-set success 69.2 vs 68.9, s/gate 0.787 vs 0.822 (-4.3 %), pl3 1.12 vs 1.31 s (-15 %), split-S 0.72 vs 0.83 s
  (-13 %); old_hard -3.5 (within the 5-point rule); split set 81.1 / 79.9 % (base 77.5 / 78.1), U -> L 0.74 vs 0.84 s.
- Mean speed on successful flights barely moved (14.6 -> 14.8 m/s): the gain is quicker elements and ~2 % per ordinary gate.
- Arm B (k_fast) alone did nothing for s/gate (fs1b, fs1e); A+B in between; the gate-time bonus is the working mechanism.
- Pod restart for extra phase-2 arms failed (host GPU taken); no new pod (keeps ~$2.4 reserve).
- Phase 2 (02:44, from fs1f 600 = runs/fs2_base/start.pt): fs2a (Studio, consolidation, PID 34743, ETA ~03:45), fs2b (M1 Max, push
  r_gate_fast 45 / r_time 0.04, ETA ~05:15). fs2c (Studio, chained on fs2a's PID by a waiter, coordinator's request): mid push
  r_gate_fast 40, r_time 0.03, with the consolidation recipe (lr 2e-4 decaying from 150, std 0.15 -> 0.08, old_share 0.55), 800 iterations,
  ETA ~04:40. p2eval waits for fs2c and includes fs2a/b/c ckpts 200-800.

## 24 Dec 2026 05:15-06:20 AEDT: phase 2 results, final pick, videos

Studio, fast set seeds 11/12 (success % / s per gate / pl3 time s / split-S time s); old_hard and gen2 2000 episodes, seeds 11/12:

| ckpt | fast set | old_hard % (s/gate) | gen2 % |
|---|---|---|---|
| dv1c 400 (base) | 68.9 / .822 / 1.31 / .83 | 93.2 (.801) | 85.4 |
| fs1f 600 (phase-1 winner) | 69.2 / .787 / 1.12 / .72 | 89.7 (.767) | 85.3 |
| fs2a 200 / 400 / 600 / 800 (consolidation) | 61.4 / .783, 63.3 / .782, 69.9 / .785, 71.3 / .788 (pl3 1.14, split .77) | 600: 86.3; 800: 88.6 (.763) | 600: 83.9; 800: 85.6 |
| fs2b 200 / 400 / 600 / 800 (push 45) | 64.2 / .782, 58.3 / .780, 57.5 / .773, 64.8 / .780 (pl3 1.07, split .70) | 200: 87.6; 800: 88.4 (.761) | 200: 78.6; 800: 83.5 |
| fs2c 200 / 400 / 600 / 800 (mid push 40 + consolidation) | 62.6 / .785, 62.4 / .780, 62.2 / .784, 69.7 / .788 (pl3 1.11, split .72) | 800: 88.1 (.770) | 800: 86.2 |
| fs1d 1200 | 64.8 / .794 / 1.13 / .73 | 88.7 (.773) | 82.3 |

- **Final by the rule (fastest fast-set s/gate with fast-set and old_hard success within 5 points of the base): fs2b ckpt_00800**
  (runs/fs1/FINAL, runs/fs1/final.pt, pick2.json): s/gate 0.780 (-5.1 %), pl3 1.07 s (-18 %), split-S 0.70 s (-15 %), lap 8.73 vs 9.22 s,
  but fast-set success 64.8 vs 68.9 (-4.1), old_hard 88.35 vs 93.2 (-4.9, at the limit), pl3 / split element rates 94 / 96 (base 96 / 97),
  split set 76.8 (base 77.8), pl3 set 80.7 (base 83.5), gen2 83.5 (base 85.4).
- **Safer alternatives at almost the same speed:** fs2a 800 (fast set 71.3 % / .788, old_hard 88.6, gen2 85.6) and fs1f 600 (69.2 % / .787,
  old_hard 89.7, gen2 85.3, split set 80.5). They give up 0.007-0.008 s/gate against fs2b 800 for +4-6 points of fast-set success.
- Average speed on successful flights rose only 14.6 -> 14.9 m/s, top speed 24.1 -> 24.5: the time saved is mostly in the elements.
  Across all checkpoints s/gate stays within 0.77-0.79 once the gate-time bonus is on; pushing harder (fs2b) buys ~0.01 s/gate at a
  cost of success.
- **Videos** (Studio; M1 Pro still unreachable): media/fast_long/ (new folder, 9 mp4 + clips.jsonl + README.md with the stats table),
  copied with cp -n to the main repo's media/fast_long/. Three fast-set courses (641: 15 gates, base 13.30 s vs 11.91 s; 388: 13 gates,
  12.08 vs 11.57 s; 596: 15 gates, split-S before the loop, 14.30 vs 13.11 s): full course real time, element section at 0.25x, and
  base | fast side by side with HUD time and speed.
- Runpod total: pod t77fsl864yksf3 ran 11:57-14:30 UTC ($1.09/h), stopped and verified EXITED; balance $2.43 left. Pod luasy9rev4ung9
  untouched (could not start); vtnl07aslgoxt2 untouched.

## 24 Dec 2026 08:30-09:15 AEDT: fs3 speed teachers launched (fs3a Studio, fs3b M1 Max), from fs2a ckpt_00800

Owner's request: two speed teachers from fs2a 800 with the fs2 course mix; no 5-point rule this time (report each arm's fastest
checkpoint and the fastest with fast-set success >= 50 %). Success rule and the 0.5 s stop after the last gate unchanged.

- New EnvCfg terms (env.py, off by default, commit 5d57aed; tests/test_fast3.py, 5 tests with hand box/cylinder distances; 447 pass):
  - `r_lap_fast`, `lap_ref`: on success, r_lap_fast * n_gates * max(0, 1 - (lap / n_gates) / lap_ref). Only for flights that started
    at the real start (`gate0 == 0`; mid-leg/loop/dive starts would look fast).
  - `k_near`, `near_clear`: per step k_near * max(0, near_clear - c) / near_clear, c = smallest clearance (surface to the 0.17 m
    sphere) to the window's obstacles and to the frames of the next and the last passed gate; not charged on the crash step.
- Reward check (scripts/fs3_reward_check.py, fs2a 800 deterministic, 1024 training-mix courses, seed 11; runs/fs3/reward_check.jsonl;
  terms = full return minus a copy with the term zeroed, same flights). fs2a there: 73.2 % success, 0.776 s/gate.
  | arm | return (succ / fail) | gate-time bonus | lap bonus | near | crash | smooth+rate | gate+finish | time | progress etc. |
  |---|---|---|---|---|---|---|---|---|---|
  | fs3a | 455 (543 / 213) | 234 (28.2 per gate, succ.) | 77 (11.2 per gate) | -3.2 | -8.0 | -6.9 | 90 | -21 | 93 |
  | fs3b | 858 (1027 / 397) | 467 (56.3 per gate) | 230 (33.6 per gate) | 0 | -1.3 | -0.05 | 90 | -21 | 93 |
  r_gate_fast 60 for fs3a: its per-gate bonus (28) stays below the crash penalty (30) plus the gates a crash forfeits, so it does not
  buy risk on its own; kept. fs3b uses rew_scale 0.05 (half), so its scaled return (~43) stays near fs2a's (~41 at 0.1).
  Both runs: 30 critic-only warm-up iterations (the return changed), then PPO.
- Commands: runs/fs3/arms.sh (train_arm.sh, OLD=0.5 RESET=0.15 LRMAX=2e-4 DECAY=600 FSTD=0.08 ITERS=1000, save every 100).
  - fs3a "fast but safe" (Studio, seed 131, PID 61520, 08:31): r_gate_fast 60, gate_tau 1, r_time 0.03, priv_leg_time,
    r_lap_fast 50, lap_ref 1.0, k_near 0.5 below 0.3 m, r_crash 30.
  - fs3b "speed over everything" (M1 Max ~/drone-ai-remote/fast, seed 132, PID 36086): r_gate_fast 120, r_lap_fast 150,
    r_crash 5, k_smooth 0.0015 (a tenth), k_rate 0, no near-miss cost, rew_scale 0.05.
- Unattended driver runs/fs3/driver.sh (PID 63102): fast set seeds 11/12 for every fs3a checkpoint after fs3a ends; copies fs3b back
  (rsync every 5 min while it runs, evaluating finished checkpoints) and evaluates it; scripts/fs3_report.py (table, picks,
  runs/fs3/speed_vs_success.png); old_hard + gen2 for the picks; 3-way clips fs2a 800 | fs3a pick | fs3b pick (scripts/fast_media3.py,
  the >= 50 % picks) into media/fast_long_v2/ + README; cp -n to the main repo. Log runs/fs3/driver.log, marker runs/fs3/ALL_DONE.
- M1 Pro: still unreachable by ssh (timeout at 08:40), so no work there.
- Speed at start: fs3a ~4.5 s/it while the reward checks shared the Studio, ~1.9 expected alone; fs3b ~4.6 s/it. ETA both ~10:30-11:00,
  evaluations + clips ~12:00.

## 24 Dec 2026 09:40 AEDT: fs3 driver v2 launches the students automatically

Coordinator: the owner already asked for the students ("use fs2a to teach the student to be the fastest"). driver.sh (PID 63102,
still waiting for fs3a, no stage done) stopped and replaced by runs/fs3/driver2.sh (PID 63841, log runs/fs3/driver2.log):
fs3a evals (fs3b checkpoints evaluated as they arrive) -> fs3a pick -> s2v starts on the Studio (student-fast worktree) -> rest
of the fs3b evals (niced) -> fs3b pick -> s2w starts on the M1 Max -> old_hard/gen2 for the picks, report, 3-way clips (niced, after
s2v has started) -> waits for both students -> Studio evals. Teacher for the student: fastest checkpoint with fast-set success
>= 50 %; for fs3b, if none, the highest-success checkpoint from iteration 700 on (fs3_report.py --stage student; rule in report.md).

## 24 Dec 2026 11:39-12:30 AEDT: fs3 picks, students started, then restarted from ckpt_01000 (coordinator)

- driver2: fs3 report written 11:39 (runs/fs3/report.md, speed_vs_success.png); clips (fs2a 800 | fs3a 800 | fs3b 800, 3 courses,
  real time + 0.25x elements) in media/fast_long_v2/ (cp -n to main) at 12:22. Automatic picks were fs3a 800 and fs3b 800.
  s2v (Studio, from fs3a 800) started 10:27, ~21 s/it; s2w (M1 Max, from fs3b 800) ~26 s/it.
- Coordinator: those picks are noise-driven. Late-checkpoint s/gate differs by 0.002-0.006 (within noise) while success swings ~15
  points, and 800 is the worst trade-off in both arms (fs3a 800 58.0 % / 0.777, old_hard 79.4 %; fs3b 800 50.7 % / 0.773, old_hard
  80.3 %). The 1000s are as fast and safer (fs3a 65.6 % / 0.779; fs3b 61.1 % / 0.781), and students copy crash habits.
- 12:25: driver2 stopped; s2v stopped at iteration ~300 and s2w at ~120. Folders kept and renamed s2v_fs3a800_stopped
  (student-fast) and s2w_fs3b800_stopped (M1 Max ~/drone-ai-remote/student_fast), each with a STOPPED note.
- 12:25: s2x started on the Studio (student-fast, PID 71531) from fs3a ckpt_01000; s2y on the M1 Max (PID 56577) from fs3b
  ckpt_01000; otherwise the same settings (runs/student_fast_plan/train.sh, 800 iterations). launch.sh: optional run name; fixed a
  macOS `cp -n` non-zero exit that stopped the Studio launch under set -e.
- runs/fs3/driver3.sh (PID 71556): old_hard + gen2 for fs3a/fs3b 1000 (niced) -> report.md regenerated with a supersede note (also
  media/fast_long_v2/NOTE_student_teachers.md) -> waits for s2x and s2y -> Studio evals (results/student_fast/) -> runs/fs3/ALL_DONE.
- ETA: s2x ~17:15, s2y ~18:20, student evaluations ~20:00.

## 24 Dec 2026 12:55-14:00 AEDT: rate-saturation check; hard courses (multi-loop, hairpin, long tracks); hd1 driver

**Task 1: rate saturation** (scripts/rate_sat.py, fast set, first 384 courses, seed 11, Studio MPS; results/fast/rate_sat.jsonl).
Share of steps by command; element steps = legs to x+1/x+2 (pl3) and to L (split-S):

| | thrust >= 0.95: all / elements | any rate cmd >= 0.95: all / elements (pl3, split) | body rate > 0.9 max_rate on elements: roll / pitch / yaw |
|---|---|---|---|
| fs2a 800 (70.3 %, 0.786 s/gate) | 85.6 % / 95.7 % | 12.0 % / 7.1 % (5.8, 9.1) | 1.6 / 3.9 / 0.4 % |
| fs3a 1000 (62.5 %, 0.779 s/gate) | 87.3 % / 96.1 % | 14.0 % / 12.1 % (11.2, 13.8) | 1.3 / 6.9 / 1.9 % |

Mean achieved rates are 0.2-0.4 of max_rate (12, 12, 6 rad/s); 95th percentile up to 0.99 (pl3 pitch). **Verdict: thrust is pinned at
+1 almost all the time (96 % inside the elements, 86 % overall), rates far less often, so the ~0.78 s/gate ceiling is thrust-to-weight
(and drag), not the rate limits. No higher-rate arm.** (QuadParams.max_rate is already settable through --phys, but evaluate() /
load_policy do not apply a checkpoint's phys, so a rate arm would first need that.)

**Task 2: harder courses** (all off by default, bit-identical; tests/test_hard.py, 25 tests with hand geometry; full suite 472 passed):
- Multi-loop power loop (TrackCfg.mloop_*; coursegen.add_mloop): the three-gate loop chained 2-3 times with separate gates: x, top 1
  (h above, (i - 1/2) s sideways, facing back), bottom 1 (s sideways), top 2, bottom 2 (2 s), ...; h and s 1.92-4 m (touching 30 %),
  each loop pl3_ok (same circle as pl3). Not on courses with a pl3 or same-gate loop or moving obstacles. Placement rejected if the
  element leaves the arena, comes within 3 m of other gates, or the exit leg is < 6 m, meets the next gate's heading at > 60 deg, or
  comes within 3 m of other legs. mloop_room keeps 2 x max loops columns free.
- 180-degree hairpin (TrackCfg.hp_*; coursegen.add_hairpin): inner gate A, new gate B 2-8 m to one side, -1..2 m along, height +-1 m,
  facing back (up to 20 deg toward the exit); the rest of the course moved rigidly (A -> B, turned) so the next leg leaves 20-60 deg
  away from the approach. Never on a gate of another element or the gate before one, not on moving or dive courses; legality as the
  split-S (lead 6 m, slopes, arena, 3 m between the course before A and after B, turn room).
- track.pl3_legs threshold 6 -> 8.5 m so hairpin legs (<= 8.25 m) get the element frame, shaping waypoint and no view/xt cost. Checked:
  0 legs change on 2048 fs-mix courses and on the fast/split/pl3 sets. New helpers hairpin_legs, element_runs (loop runs, loop count).
- Long tracks: long_share / long_gates (15-20 base gates), gates_hi (cap for the other gen courses), old_max_gates (cap for the
  original sampler, else it would draw up to max_gates).
- Fixed (latent): split-S and dive turned/moved obstacles in MovingTrackState batches without moving their motion centres, so
  Track.advance put them back (only with move_share > 0 and those elements; no recipe used both). _sync_centres now.
- Moving obstacles: the fs teachers observe the planned route (route_obs 6, k_xt 0.05), so **moving obstacles stay out of their
  training** (AGENTS.md "Moving obstacles need a live route"). Evaluation on moving sets uses the live route (route_replan 20).
- Test sets (scripts/hard_eval.py --make-testsets, CPU, never overwritten; 28 gate columns, density normal 25 / dense 75 %):
  - results/hard/hard.pt (seed 2041): 1024 = 768 static courses with a loop element on every one (pl3 285, multi-loop 483 of which 3
    loops 261), split-S 388, hairpin 378, + 256 moving courses (255 with motion); 340 with 15+ base gates; 3-28 gates (mean 14.4),
    48.6 obstacles per course.
  - mloop.pt (512, 3 loops on 267), hairpin.pt (512), moving.pt (512, normal/dense 50/50), long.pt (512, 18-23 gates with pl3 +
    split-S, 81.7 obstacles).
- train.py --hard-ramp N: mloop_share, hp_share, long_share ramped from ~0 over N iterations.
- Mix measured for H1 (1024 CPU courses, mloop 0.3 / hp 0.22 / long 0.2): pl3 42.5 %, multi-loop 14.3 %, split-S 46.9 %, hairpin
  15.7 %, dive 6.3 %, same-gate loop 2.4 %, plain 7.9 %, 15+ base gates 12.4 % (long_share 0.35 used: ~20 %), 41 obstacles.

**Baseline on the hard set** (Studio, seeds 11/12, route_replan 20 on moving courses): fs3a 1000 success 44.6 / 43.9 %, 0.774 /
0.771 s/gate; moving 60 / 58 %, long 30 / 31 %; pl3 element 96 %, multi-loop completion 57 / 59 % (2.6 s, failures HIT_GATE),
split-S 97 / 96 %, hairpin 70 / 75 % (0.65 s). (Element sets and fs2a 800: runs/hard/baseline.log, results/hard/eval_studio.jsonl.)

**Task 3 plan** (runs/hard/driver.sh, log runs/hard/driver.log):
- Base fs3a ckpt_01000: its old_hard is 87.55 vs fs2a 800's 88.6 (within 5); gen2 82.5.
- hd1a (H1, Studio) when s2x exits: runs/hard/train_arm.sh, fs3a speed terms (r_gate_fast 60, r_lap_fast 50, k_near 0.5, r_time
  0.03), r_crash 30, success rule unchanged; fs mix (old_share 0.45, pl3 0.4, split 0.55, dive 0.3, loop 0.03, density
  0.05/0.1/0.3/0.55) + mloop 0.3, hp 0.22, long 0.35, ramped over 300 iterations; 4096 envs, 1200 iterations, lr 2e-4 decaying from
  800, reset std 0.15, final std 0.08, 10 critic-only iterations, seed 141.
- hd1b (H2, M1 Max ~/drone-ai-remote/hard) when s2y exits: the same with seed 142 and mloop 0.4 / hp 0.3 (no rate change).
- Evaluations on the Studio every 200 iterations (hard, fast, split, pl3; seeds 11/12), old_hard + gen2 from 800, element sets at
  1200; scripts/hard_report.py pass rule vs fs3a 1000 (old_hard / gen2 within 2, pl3 element >= 88 %, split within 3); final ->
  runs/hard/FINAL; videos media/hard_courses/ (scripts/hard_media.py), cp -n to the main repo.
- 14:05: driver runs/hard/driver.sh started (PID 75204, log runs/hard/driver.log); it waits for s2x (PID 71531). M1 Max copy
  ~/drone-ai-remote/hard = commit dc6967b, .venv -> ../dive/.venv, base runs/hard_base/fs3a_ckpt_01000.pt (md5 1cc631eb...). Markers:
  runs/hard/h1.started, h2.started, h2.synced, evals/<run>_<it>.done, base.done, report.done (FINAL), videos.done, ALL_DONE.
  Bank renewal of the hard mix is ~1.7x the fs mix's (refpath on more legs; fs3a stalled ~4 min per bank on the Studio).
- 14:10: hard-set baselines finished (Studio, seeds 11/12; success % / s per gate; element completion %):

  | set | fs3a 1000 | fs2a 800 |
  |---|---|---|
  | hard (1024) | 44.6 / 43.9, 0.773; pl3 96, multi-loop 57 / 59 (2.66 s), split 96, hairpin 70 / 75 (0.65 s) | 52.7 / 54.0, 0.780; pl3 98, multi-loop 65 / 67, split 97, hairpin 74 / 81 |
  | mloop (512) | 45.9 / 46.7, 0.718; multi-loop 58 / 58 | 54.3 / 53.3, 0.716; 67 / 66 |
  | hairpin (512) | 46.9 / 48.2, 0.803; hairpin 68 / 73 | 52.7 / 54.9, 0.811; 71 / 71 |
  | moving (512, replan 20) | 69.1 / 70.5, 0.817 | 69.7 / 72.9, 0.823 |
  | long (512, 18-23 gates) | 42.6 / 43.0, 0.814 | 50.2 / 52.1, 0.823 |

  fs2a 800 is safer everywhere (+6-9 points) at +0.007 s/gate. Base stays fs3a 1000 by the stated rule (old_hard within 5 of fs2a).
- 17:16: hd1a launched on the Studio by the driver (PID 94281), ~1.8 s/it plus ~6 min per bank; iteration 800 at 18:46.
- 18:36: hd1b launched on the M1 Max (PID 57809; the driver logged an empty PID: a local ~ expansion in its echo, fixed in the
  script for reruns).
- hd1a Studio evals (seeds 11/12): hard 42.2/40.2 (200), 47.9/48.1 (400), 49.7/50.3 (600) vs base 44.6/43.9; multi-loop completion
  57 -> 84 -> 88 %, hairpin 72 -> 80 -> 85 %, s/gate 0.773 -> 0.76; fast set 55 / 61 / 55 % (base 65.6) during the high-std phase.
- 19:33-20:23: multi-loop preview clips (owner's request via the coordinator; scripts/mloop_preview.py, Studio, one render at a
  time while hd1a trained): hd1a ckpt_01000 vs fs3a 1000 on results/hard/mloop.pt, seed 11 (whole set: hd1a 66.0 %, 0.709 s/gate;
  fs3a 45.9 %, 0.719). Course 197 (2 loops, lap 7.94 s, loops 2.36 s; fs3a failed), course 150 (3 loops, lap 8.85 s, loops 3.25 s;
  fs3a 8.81 s), course 7 (3 loops, HIT_GATE on the first top gate). Real time, 0.25x and side by side each: 9 mp4 + README.md +
  clips.jsonl in media/hard_courses_mloop_preview/, cp -n to the main repo.
- 20:30: hd1a against the pass rule (Studio, seeds 11/12): ckpt 800 hard 46.3 %, old_hard 76.2, gen2 73.1; ckpt 1000 hard 52.2 %
  (0.763 s/gate), multi-loop 93 %, hairpin 87 %, pl3 element 94 %, but old_hard 81.3 (base 87.5), gen2 74.4 (base 82.5), split set
  70.0 (base 75.9), fast set 57.1 (base 65.6): FAILS (forgetting, as in earlier element runs before consolidation).
  runs/hard/consol.sh (watcher, log runs/hard/driver.log) then runs consolidation hd1c on the Studio automatically as soon as hd1a's
  1200 is evaluated, if hd1a's best still fails: from that checkpoint, old_share 0.6, mloop 0.12, hp 0.1, long 0.15 (pl3 0.4, split
  0.55 as before), 600 iterations, lr 1.5e-4 decaying from 100, reset std 0.12 -> final 0.08, no ramp, seed 143 (the fs2a / sp1e
  recipe); evals 200/400/600 incl. old_hard + gen2; report2.md / FINAL2 over hd1a, hd1b, hd1c; clips of FINAL2 if it differs.
  train_arm.sh takes OLD (old_share) from the environment now.

## 24 Dec 2026 (evening): new elements, branch `elements` (worktree .claude/worktrees/elements, from tilt2 8f23ada)

Owner's request via the coordinator: loop-de-loop (5 gates), random horizontal gates, more moving obstacles incl. blocks moving
up and down, sliding gates; then a teacher that flies them, trained gradually from the hard-course teacher (hd1a ckpt_01200).
- Code (commit fd122a1, 512 tests pass, 40 of them new in tests/test_elements.py):
  - TrackCfg (all off by default, older courses and checkpoints unchanged):
    - `ldl_share`: loop-de-loop G1 upright -> G2 flat, flown upward -> G3 upright, opposite heading (flown inverted) -> G4 flat,
      flown downward -> G5 upright; radius 1.6-2.8 m, G5 offset sideways 1.92-3 m (a frame width plus) and forward 0-1.5 m;
      feasibility as pl3_ok on the loop diameter;
    - `hg_share`: up to 2 horizontal gates per course on ordinary legs, flown climbing or diving;
    - `vmove_share`: floating blocks bob vertically, 0.3-1.2 m, 0.3-1.2 rad/s, ground and ceiling clearances;
    - `mg_share`: sliding gates, sideways or up/down, 0.5-2 m travel, 2-5 s period, no rotation; clearances checked against obstacles.
  - Pass rule for sliding gates: the opening at the swept sample's time (course.py MOVING GATES); frame contact also with the moving frame.
  - Env: `priv_gate_vel` (critic only, appended after priv_leg_time so the critic graft holds); `xt_moving_off` (no cross-track
    cost on legs with a moving obstacle or sliding gate).
  - one_hot in observe() replaced by a comparison (one_hot reads the max: a GPU sync; caught by the new dispatch-level no-sync test).
- **Routes on moving courses (the known issue):** training uses the live route as every evaluation does (`route_replan=20`, capped
  at 0.5 m per step) and switches off k_xt on legs with anything moving (`xt_moving_off`). The re-planned route only knows current
  positions, so penalising distance from it would teach the policy to fly into an obstacle's future position; dodging is left to the
  obstacle observations (which carry positions) and the crash penalty, and the critic sees obstacle and gate velocities.
- Test sets (results/elements/, seeds 2051-2055, `scripts/elem_eval.py --make-testsets`): ldl (512, all with a loop-de-loop),
  hgate (512, 834 horizontal gates, 421 climbing), movers (512; 511 moving in plan, 463 bobbing), mgate (512, 1683 sliding gates),
  everything (1024, mixed: ldl 177, hgate 219, moving 210, bobbing 426, sliding 207, loops 445, split 333, hairpin 192).
- Geometry preview (media/elements_preview_20261224/, `scripts/elem_preview.py`): scripted kinematic loop-de-loop (R 2.4 m, offset
  2.1 m side, 0.9 m forward; the course rules accept all 5 passes), real time and 0.5x; hd1a 1200 on hgate / mgate / movers / ldl.
- 21:26: **el1a** launched on the Studio (PID 16377): `runs/el/train_arm.sh el1a runs/el_base/hd1a_ckpt_01200.pt 151 mps`
  (hd1 recipe + ldl 0.3, hg 0.25, vmove 0.3, mg 0.3, move 0.15, ramped over 300 iterations by the new `train.py --elem-ramp`;
  old_share 0.45; route_replan 20, cap 0.5, xt_moving_off, priv_obst_vel, priv_gate_vel; latency walk; 4096 envs, 1200 it).
  Training mix at full shares (1024 drawn): ldl 21 %, hgate 17 %, bobbing 26 %, sliding 16 %, moving in plan 16 %, pl3 40 %,
  multi-loop 13 %, split 36 %, hairpin 11 %, no element 16 %.
- 22:03: el1a stopped before its first iteration and relaunched (PID 19877): a bank of 16384 element-mix layouts takes ~25-30 min
  on the Studio's GPU (refpath validation of the longer courses dominates: 108 s per 1024), and the first launch spent 37 min
  without starting. Now bank_size 8192, renewed every 9600 steps (200 iterations), ramp 400 (banks at 0 / 200 / 400 carry
  0 / 50 / 100 % of the element shares). Old folder kept as runs/el1a_aborted_bank (STOPPED note).
- 22:03: driver `runs/el/driver.sh` (PID 19949, log runs/el/driver.log): base on the hard sets; el1a / el1b evaluated at
  300/600/900/1200 (element sets; old_hard + gen2 and hard sets from 900); report `scripts/elem_report.py` -> runs/el/FINAL;
  consolidation el1c on the Studio if the pick fails (old_share 0.6, element shares x~0.6, 600 it, lr 1.5e-4 from 100, std
  0.12 -> 0.08); clips of the final teacher with `scripts/elem_media.py` into media/elements_<run>_<date>/, cp -n to main.
  gen_suite flies route policies with their training route_replan (20); on the static old_hard / gen2 courses the re-planned
  route equals the start route (legs without motion), so the base (flown with 0) stays comparable.
- 21:35: **el1b** queued on the M1 Max (~/drone-ai-remote/elements/runs/el1b/launch.sh, waits for hd1b PID 57809): gentler arm,
  ldl 0.18, hg 0.15, vmove 0.2, mg 0.2, move 0.1, ramp 500, old_share 0.5, seed 152 (bank settings as el1a's relaunch).
- Base hd1a 1200 on the new sets (Studio): ldl set 15.2 / 14.6 % success, loop-de-loop completion 18.8 / 17.4 % once G1 is
  reached (most flights end on G2, the first flat gate).
- Base hd1a 1200, rest of the element sets (Studio, seeds 11/12, success %): hgate 0.0 / 0.0 (0.6 / 0.2 % of horizontal gates
  passed once reached), movers 70.3 / 69.1, mgate 50.6 / 49.4 (sliding gates passed 86 %; up/down 92 %), everything 42.8 / 42.8
  (ldl 18 / 16 %, hgate 0.5 %, sliding 88 / 86 %, pl3 95 / 97 %, multi-loop 93 %, split 99 / 97 %, hairpin 79 / 82 %).
- Geometry preview copied (cp -n) to the main repo: media/elements_preview_20261224/ (README there).
- 22:19: daily reel media/daily_reel/reel_20261224.mp4 (7 clips, ≤20 s each: fast_long_v2 3-way, hd1a multi-loops, ldl
  geometry, hd1a 1200 on ldl / sliding gates / movers; README_20261224.md), `scripts/daily_reel.sh`; cp -n to the main repo.
- Startup cost: train.py builds the bank twice when resuming (set_curriculum at line 151 and again after loading), so a run
  of the element mix takes ~20-25 min before its first iteration on the shared Studio.
- 22:25: el1a training (first iteration ~22:23): ~3.4 s/it while the driver evaluates, start success 72-76 % on the training
  mix (hd1a's own mix level). ETA iteration 1200 ~01:30-02:00 including bank builds (every 200 it) and selection evals; the
  driver evaluates 300/600/900/1200 and writes runs/el/FINAL, then el1c if needed, then the clips.
## 24 Dec 2026 20:55-23:30 AEDT: simulator speed-up (branch perf, worktree .claude/worktrees/perf, from tilt2 8f23ada)

Owner's request: make teacher training and evaluation faster on MPS without changing results beyond float rounding; fused
physics kernels approved. The Studio was shared the whole time (hd1 evals, el1a training, elem/gen_suite evals of other agents);
the "idle" numbers below were taken in the few minutes nothing else ran, all others are marked shared.

**Profile** (scripts/profile_train.py; Studio, 4096 envs, the hard mix of runs/hard/train_arm.sh, fs3a ckpt_01000, idle GPU):
2.20 s per iteration (89k env steps/s). With a GPU sync around each part (2.38 s):

| part | ms/iteration | share |
|---|---|---|
| PPO update (4 epochs x 8 minibatches of 24576; backward + Adam) | 720 | 30 % |
| policy forward (48 rollout calls ~105 ms, 32 update minibatches ~370 ms) | 530 | 22 % |
| RaceEnv.observe | 255 | 11 % |
| RaceEnv.step rest (reward, termination, stats) | 250 | 11 % |
| QuadSim.step (5 substeps) | 217 | 9 % |
| Track.check (swept collisions) | 185 | 8 % |
| RaceEnv.reset_mask | 179 | 8 % |
| GAE, stacking, sampling | 41 | 2 % |

ATen ops (~ kernel launches) per env step (runs/perf/count_ops.py): 2484 = physics 635, observe 420, reset 416, check 326, rest 687.
The PPO update is GEMM-bound, not launch-bound: a 24576 minibatch takes 32 ms (fwd 11.6 + bwd 20). Of that, the two pooled
ObstacleEncoders are ~78 % (idle M1 Pro: 115 of 146 ms fwd+bwd): their per-slot layers run on 147k rows and the weight-gradient GEMMs
with a 147k-long reduction reach only ~0.5 TFLOPS on MPS. Not changed (see open points).

**Bigger than the iteration itself: layout banks and selection evals.** hd1a's metrics show ~2.2 s/iteration, but every bank renewal
(every 150 iterations) took 300-435 s and every selection eval (1024 episodes, every 100 iterations) ~100 s, i.e. bank renewals were
~40 % and evals ~18 % of the wall time. 84 % of a bank build was refpath.shortest's visibility test (a (B,M,M,O,V) tensor, chunks
of only 41 legs), most of the rest small torch.cdist calls (1438 per 1024 layouts) in the route growth.

**Changes** (all on by default on MPS float32; DRONERL_FUSED=0 restores the original code everywhere; CPU/CUDA always run it):
- dronerl/metal.py: torch.mps.compile_shader helper; kernels are compiled with `fp math_mode(safe)` and `fp contract(off)`, which
  makes elementwise arithmetic, sqrt, sin/cos/atan2 match the MPS PyTorch ops bit for bit when the operation order is the same.
- QuadSim: the whole control step (gusts, IMU bias walk, battery, 5 PID/mixer/motor/rigid-body substeps) is one Metal kernel, one
  thread per env, same operations in the same order. Noise is still drawn by torch from the step generator and the delay buffer and
  latency walk stay in torch, so the random streams are untouched; every state tensor is a new tensor (replace-not-modify). 3.7 ->
  0.36 ms per step at 4096 envs (idle). `QuadSim.backend` is "metal" or "torch".
- refpath: the segment-polygon visibility test is one Metal kernel (no temporaries), so chunks are ~100x larger: routes, lengths
  and blocked counts bit-identical; reference() 5.1 -> 0.16 s for 1024 courses.
- metal.cdist_min: torch.cdist (its matrix-multiply formula, reproduced bit for bit incl. the FMA order) reduced by min over
  blocks, for the route growth and obstacle clearance in coursegen/track. Bank of 1024 hard-mix layouts: 29.7 -> 5.7 s (idle,
  refpath kernel only), shared A/B with both kernels 36.6 / 59.3 -> 9.9 / 11.4 s.
- Optional `scripts/train.py --compile` (DRONERL_COMPILE=1): torch.compile of RaceEnv.observe, Track/Course.check, the reward and
  termination block (moved unchanged from step() into RaceEnv._outcome), the reset (RaceEnv._reset_states_pure: all random draws are
  made first, in the original order, then pure tensor code; QuadSim.reset_draws), bank resets (Track._reset_from_bank) and the
  rollout forward. Inductor needs max_fusion_unique_io_buffers=24 on Metal (31-buffer limit); graphs inductor fails on (seen:
  Track.check on moving courses) run eagerly (dynamo suppress_errors).
- Code motion is exact: with DRONERL_FUSED=0 the training env of this branch is bit-identical to tilt2 over 300 steps with resets,
  bank, retries and mid-course starts (runs/perf/bitcheck.py).

**Speed** (Studio):
- Training iteration, interleaved in one process (scripts/profile_train.py --ab, shared GPU): reference 7.15 s, fused 6.16 s (x1.16),
  fused + compile 3.97 s (x1.80); first, least-loaded round 4.58 / 2.97 / 2.21 s (x2.07). Idle estimate from the parts: ~2.2 ->
  ~1.4 s; the rest is the GEMM-bound PPO update.
- Selection eval of 1024 hard-mix episodes (seed 777, shared): reference 171 s (64 s building courses + 107 s flying), fused 46.7 s
  (12 + 35; x3.7), fused + compile 35.0 s (15 + 20; x4.9).
- Bank renewal of 16384 layouts: ~475 s -> ~90 s or less (idle, x5+).

**Equality** (tests/test_fused.py, 14 tests; full suite passes):
- physics: one fused step from the same state as the reference, 120 steps x 2048 random states (aggressive actions, masked resets,
  full randomisation, wind, latency walk, T/W 3-10, no ground effect): within ~1e-5 relative (pos 1e-5 m, quat 2e-6); noise, delay
  and command tensors bit-identical. 200 free-running steps stay as close to the reference as the MPS reference is to the CPU one.
  Masked resets keep the other envs bit-identical, snapshots taken before step() are never modified, hover is an equilibrium.
- refpath kernel, cdist_min and whole bank builds of the hard mix: bit-identical to the PyTorch code.
- compiled env vs eager: same gates, crash reasons and done flags over 150 steps with auto-resets; obs/reward within 1e-3.
- Same checkpoint (fs3a ckpt_01000), fixed test sets, seeds 11/12, Studio (results/perf/eq_*.jsonl):

  | set | reference | fused | fused + compile |
  |---|---|---|---|
  | hard (1024) success % | 44.6 / 43.9 | 44.9 / 44.3 | 44.6 / 44.5 |
  | hard s per gate | 0.7736 / 0.7713 | 0.7731 / 0.7715 | 0.7730 / 0.7714 |
  | fast (1024) success % | 65.0 / 66.1 | 64.9 / 66.2 | 65.0 / 66.2 |
  | fast s per gate | 0.7778 / 0.7808 | 0.7779 / 0.7807 | 0.7779 / 0.7806 |

  All within one standard error (~1.5 points).

**Switching training over:** nothing to do for the fused kernels (default on MPS); add `--compile` to train.py for the rest. The
first iteration and the first selection eval compile for ~10-60 s. Not merged into tilt2 (commit only on this branch).

**Open points:** the PPO update is now most of an iteration and is dominated by the ObstacleEncoders' long-reduction weight-gradient
GEMMs and elementwise passes (a chunked weight-gradient, prototyped on the M1 Pro, gives only -20 % per encoder; a fused encoder
kernel would be the real fix). Bank builds are now dominated by coursegen._route's per-leg loop (~50 retries x 28 legs of small
kernels per chunk); one Metal kernel per route attempt would remove most of it (draws stay in torch; the trig matches bit for bit).
The M1 Pro (16 GB) cannot run the 4096-env hard-mix profile (GPU memory ~18 GB): only microbenchmarks were run there.
- ~22:50: merged branch `perf` (aee1fd1: fused Metal physics and route kernels, opt-in --compile) into `elements`, as the
  coordinator asked. Conflicts only in LOG.md and the coursegen import line. 524 tests pass. A 12-iteration smoke run of the element mix
  with --compile works (Metal physics backend, compiled env). The el1a launch on the old code (iteration ~140) was stopped
  and kept as runs/el1a_premerge. Base evaluations made on the old code were moved to results/elements/eval_studio_premerge.jsonl.
  The base (hd1a 1200) is re-measured on the merged code by the driver (element sets, hard sets, old_hard + gen2 ->
  results/gen/el_studio_el_base_hd1a_ckpt_01200.json); the report no longer reads tilt2's numbers. train_arm.sh passes --compile.
  The el1b launcher on the M1 Max was stopped before it started and is re-queued on the merged code.
- 22:44: **el1a relaunched on the merged code** (Studio, PID 24961, --compile, Metal physics backend). First iteration after ~6 min
  (bank builds much faster); 2-4 s/it while the base is re-evaluated. ETA iteration 1200 ~00:30-01:00. Driver restarted
  (PID 24972): base first, then el1a / el1b checkpoints, report, el1c if needed, clips.
- ~22:47: **el1b running on the M1 Max** (merged code, --compile; tests/test_fused.py + test_elements.py pass there, 52 tests).
  The driver copies its checkpoints back every 5 min.

## 24 Dec 2026 22:50-23:55 AEDT: perf round 2 (coordinator's list): PPO update, bank, student renderer, selection eval

Studio shared throughout (el1a training, hd1b evals); clean timings on the idle M1 Pro where noted (its project copy
~/drone-ai-remote/perf, files copied by scp). Everything is on by default on MPS and off with DRONERL_FUSED=0.

**1. PPO update: fused actor + critic ObstacleEncoders (dronerl/fastenc.py, used by ActorCritic.both).** Both encoders read the
same slot columns, so their first layers are one GEMM (bias folded in as a column of ones: addmm is several times slower than mm
on MPS), their second layers one batched GEMM; ELU + mask + max/mean pooling and its backward are one Metal kernel each; the
backward is written by hand, with weight gradients summed from row chunks by one bmm (a single GEMM with a 147k-long reduction
runs at ~0.5 TFLOPS on MPS). Outputs are bit-identical to the modules; gradients agree to ~1e-5 relative.
- Encoder pair, one 24576 minibatch fwd+bwd (M1 Pro idle): 118.6 -> 38.9 ms. Whole ActorCritic.both fwd+bwd: 146 -> 66 ms.
- PPO.update alone (4096 x 48 synthetic samples, fs3a-shaped net): M1 Pro idle 4.85 -> 2.29 s (x2.12), same losses to 6 digits
  after 2 updates; Studio shared 1.46 -> 0.94 s (x1.56).
- Training iteration (Studio, 4096 envs, hard mix, profile_train --ab 4, GPU lightly shared): reference 2.21 s, kernels 1.61 s
  (x1.37), kernels + --compile 0.99 s (x2.23).
- Tests: float64 CPU reference for outputs and all 12 parameter gradients (ties, all-off samples), amax tie rule, ActorCritic.both
  with and without.

**2. Bank builds.** Kernels for coursegen._route (one route attempt per course, one SIMD group per course, first legal try with
early exit; draws still made by torch in the original order), refpath.shortest's Bellman-Ford relaxation (one threadgroup per
problem, same Jacobi iteration and first-index ties; replaces the (B,P,M,M) candidate tensor) and its corner test (all O polygon
passes in one), and metal.masked_self_min for the 3D clearance checks of split-S, hairpins and dives (torch.cdist's mm formula
reproduced, incl. its FMA order in 3D). Bit-identical banks: 3 seeds x 1024 hard-mix layouts, every field and bank_ref equal
(runs/perf/bank_eq.py, M1 Pro). Bank of 1024 hard layouts on the idle M1 Pro: 98.1 / 66.3 / 73.5 s (original) -> 4.1 / 3.4 /
10.5 s; profile of one build (M1 Pro): _route 2.17 -> 0.28 s, shortest 2.72 -> 0.54 s, clearance checks ~1.0 -> ~0.1 s;
total 9.5 s (after round 1) -> 4.2 s.

**3. Student renderer (dronerl/fastrender.py).** render._trace ported line by line into one Metal kernel, one thread per traced
ray, shading a primitive only where it is the nearest hit so far. Covers everything the student camera uses (two-gate and long
courses, tilted gates, numbered gates with stacked-sign placement, LED strips, per-env FOV/appearance); the chase-view drone and
rainbow `marks` signs keep the PyTorch path. s2x camera config (window, numbers, LEDs, tilt, FOV 90-110), 192x192 traced ->
96x96: 768 envs on the idle M1 Pro 1114 ms -> 64 ms per frame (x17); Studio shared 256 envs 166 -> 7.8 ms (x21). Images: uint8
identical to the compiled PyTorch renderer on 768 x 96 x 96 frames; vs the eager renderer 0.0001 % of pixels differ by 1 (the
compiled and eager PyTorch paths differ from each other by exactly as much). Tests: 4 course kinds vs eager, drone fallback.
The student CNN on the same frames: 41 ms fwd+bwd per 768 images (Studio), so rendering was the student's bottleneck.
End to end (scripts/distill.py, the s2x recipe at 256 envs, 10 iterations, idle M1 Pro, runs/perf/distill_ab.sh): 66.4 s per
iteration with DRONERL_FUSED=0 -> 7.3 s with the kernels (x9.1); setup (bank of the student's course mix) ~20 min -> <1 min.

**4. Selection eval.** No cadence change needed: one 1024-episode hard-mix eval (seed 777) is now 140.5 s (original: 52.6 s
building courses + 87.9 s flying) -> 43.4 s with the kernels (3.2 + 40.2) -> 16.2 s with --compile (4.5 + 11.7); repeated evals
in one process do not recompile (14.6-15.6 s). Left as is: caching the eval courses (exact, but ~3.5 s per eval, ~3 % of wall).

Full suite: 494 passed (Studio, 435 s).
- 25 Dec ~00:05: perf 84801ea (fused obstacle encoder, faster bank builds, fast student renderer) merged into a new worktree
  `.claude/worktrees/elements2`, branch `elements-perf2` (= elements acd03d3 + perf), not into the `elements` worktree, so
  that el1a / el1b evaluations and the base re-measure keep one code path (coordinator: no restart of el1a / el1b). Conflicts
  only in LOG.md and the coursegen import line. 534 tests pass. Its runs/el_base, el1a, el1b and el1c are links to the elements
  worktree. The driver (restarted 00:05, PID 35240, between evaluations) launches the consolidation run el1c from elements2 with
  16384-layout banks every 7200 steps. Fast-forward `elements` to `elements-perf2` once this campaign has been evaluated; el2*
  launches start from elements2.

## 25 Dec 2026 00:20-01:00 AEDT: perf round 3 (distill profile, compile checks, CPU/CUDA)

All timings on the shared Studio (el1a eval/media jobs on the GPU at the same time), so absolute numbers move by ~±20 %.

**1. scripts/distill.py end to end** (runs/perf/profile_distill.py: s2x recipe from student-fast's train.sh at its real 768 envs,
CountStudent, long-course mix with window/LEDs/numbers/replan, synced timers per part, mean of iterations 2-4).
Before: 11.2 s per iteration: backward 3.7 s, env.step 1.7-1.9 s, CNN encode 1.3 s, train unroll forward 1.0-1.1 s, render 0.95 s,
sensors bookkeeping ~0.9 s, teacher 0.15 s. The train unroll (attention read + GRUCell over 100 steps at 32 sequences per chunk)
was launch-bound: ~60 small kernels per step forward and backward.
- **dronerl/fastgru.py:** the recurrence as one Metal kernel forward and one BPTT kernel backward (one threadgroup per sequence,
  one thread per hidden unit; h-independent projections and all weight gradients as batched GEMMs). MemStudent.unroll uses it on
  MPS (DRONERL_FUSED=0 or other devices: the PyTorch loop). Per chunk (T=100, B=32) fwd+bwd 74.5 -> 8.3 ms (x9). Against a float64
  CPU reference: outputs and all 22 gradients within 3e-6 relative, the same as the PyTorch MPS path (1.5e-6).
  Test: test_metal_student_unroll_matches_float64 (includes sequences with no remembered frame, GRU resets, counter input).
- **distill --compile** (sets DRONERL_COMPILE=1 like train.py): env.step ~0.9 -> ~0.8 s; small, kept as an option.
- After: **5.5 s per iteration** (x2.0): backward 1.4-1.5 s (now mostly the CNN), CNN encode 1.0 s, render 0.8 s, env.step 0.8-0.9 s,
  unroll forward 0.14 s. The CNN is compute-bound (channels_last gives identical output and no speed-up); left as is.
- distill.py and StudentPolicy use the Metal renderer by default on MPS: CountStudentPolicy two-gate eval of s2x best (seed 11,
  256 episodes) made 325 Metal render calls, 19.9 s vs 41.4 s with DRONERL_FUSED=0, success 5.1 % vs 6.3 % (same within noise).

**Bank renewal with moving obstacles.** coursegen.add_motion's per-obstacle loop was 87 % of a bank build with move_share 0.15
(10.7 of 12.3 s per 1024 layouts). On MPS it now runs only on the courses (and obstacle slots) that have a moving obstacle (one
sync at layout time): 10.7 -> 2.3 s, bank 12.3 -> 3.8 s. Bit-identical: test_moving_obstacles_identical_with_and_without_row_subset
(256 layouts, every field incl. motions and bank_ref).

**2. --compile.** Warm-up is small: cold inductor cache ~16 s extra in the first training iteration (warm cache ~3 s), plus one
recompile set for the eval env size at the first eval. train.py --resume (fs3a ckpt) + --compile + kernels with bank_steps=96
(renewal every 2 iterations) and move_share 0.15: 5 recompiles in iteration 0, 6 at the first eval (new env size), none after,
none at bank renewals; second eval none. el1a's train.log (read only): compiled env on, no recompile or cache-limit messages; its
slow iterations come every 100 (selection eval + save), not every 150 (bank renewal).

**3. CPU / CUDA.** Every Metal path is behind metal.use_fused (MPS + compile_shader + DRONERL_FUSED != 0); kernels compile lazily,
so importing fastenc/fastrender/fastgru needs no Metal. Full suite without kernels (DRONERL_FUSED=0, test_fused excluded): 472
passed. CPU smoke runs of train.py (long mix, moving obstacles, --obst-enc) and distill.py (CountStudent, --compile) finish.
distill.py and profile_train.py now default to mps, else cuda, else cpu (train.py and evaluate.py already did). --compile now also
works on CUDA (inductor; not tested on a CUDA machine; graphs that fail to compile run eagerly). torch.mps calls in scripts are
guarded by the device type. Full suite with kernels: 496 passed (Studio, shared, 659 s).

## 25 Dec 2026, 00:00-00:45: horizontal-gate diagnosis, failure breakdown, el2a (worktree elements2)

- **Why el1 learned no horizontal gates (version 1 generator):** on the hgate set the gate stood within 0.5 m of the approach height
  for 65 % of gates (median rise 0.0 m; a quarter of them the wrong way, since the height clamp at 2.0 m pushed diving gates above
  the approach), and the next gate came back the opposite way (median -0.2 m). Most gates therefore needed a dip below the gate
  and a reversal after it, not a clean quarter turn. The observation was not the problem: the flat gates are built and observed as the
  loop-de-loop's (pitch +-90 deg, yaw = heading of the leg in, the leg frame takes the gate heading, the dive waypoint 0.6 m before
  the opening). el1a passes the loop-de-loop's flat gates.
- **Version 2 (coursegen.add_hgate, TrackCfg.hg_rise):**
  - the gate stands r = 1.5-2.5 m beyond the approach height (the previous gate's), above it when climbing, below when diving;
  - r is the radius of the quarter turn from level flight into the vertical pass;
  - the next gate is moved to the exit level, r further on;
  - the direction must fit in the arena with 0.7 m margin, else the other direction is used, else the gate stays upright;
  - legs are limited to a 70 % slope;
  - obstacles are cleared around the moved next gate too.
  - `hgate_geometry()` reports rise, exit, leads and the fastest pass, vmax = sqrt(3 g r) (thrust-to-weight 4).
  - Tests (expected values from hand geometry):
    - the generator's rise equals the exit rise, both in 1.5-2.5 m, within the arena, with the neighbourhood cleared;
    - a scripted kinematic flight passes previous gate -> horizontal gate -> next gate with the course rules on every generated
      horizontal gate: level approach, quarter circle of radius r, vertical pass, quarter circle out (obstacles off for the
      straight parts; with obstacles on, the turns touch none).
  - In a training bank (8192 layouts at hg_share 0.25): 14.6 % of courses have a horizontal gate, 0.22 per course.
    Rise and exit 1.54 / 1.95 / 2.43 m (5 / 50 / 95 %), vmax 6.7 / 7.6 / 8.5 m/s, plan leads 7-24 m.
  - New sets hgate2 (512 courses, 752 gates) and everything2 (1024). 90 % of version-2 horizontal gates climb, because most
    approach heights are too low to dive 2 r under them.
- **Sliding gates and movers, failure breakdown** (scripts/elem_failures.py, Studio, seed 11, results/elements/failures.jsonl in the
  elements worktree):
  - mgate set: frame hits on the sliding gate are 136 of 253 failures for the base and 119 of 263 for el1a 900.
    Classified by the drone's offset along the motion axis against the gate's velocity at the crash:
    - base: 124 lagging, 3 leading, 8 central;
    - el1a 900: 113 lagging, 1 leading, 4 central.
    So it is timing: the policy flies to where the gate is and the gate moves away.
  - The actor cannot anticipate. It sees only the gates' current corners, has no memory (MLP), and gate velocity goes to the critic
    only (owner's rule). The same holds for moving obstacles.
  - movers set:
    - moving cylinders: base 21 of 42 hits "moved into it" (the crash point was clear 0.3 s earlier); el1a 11 of 29;
    - static obstacles still cause most hits (cylinders 40-50, boxes 13-17);
    - by where on the leg, failures cluster in the middle of the leg.
  - Fixing this needs motion information for the actor (velocities, or the corner / obstacle positions 0.1 s earlier, appended at
    the end of the actor input with zero-initialised weights) or a recurrent teacher. That is the owner's decision (it changes the
    actor observation layout); el2a keeps the rule.
- el1a 1200 (elements code, Studio, seeds 11/12):
  - passes the pass rule and beats the base: old_hard 89.7 (base 86.3), gen2 84.2 (81.2);
  - loop-de-loop completion 87 %, ldl set 70.5 %, everything 47.9 %, movers 71.9 %, mgate 53.0 %, hard 57.5 %;
  - el1c skipped (runs/el/consol.started note in the elements worktree).
- Merged perf e179585 (add_motion banks 4.6x faster). 537 tests pass.
- 00:42: **el2a** on the Studio (PID 39940, runs/el2a/cmd.sh):
  - from el1a 1200;
  - horizontal gates version 2 ramped 0 -> 0.3 over 400 iterations (`--elem-ramp-keys hg_share`), the other shares as el1a's from the start;
  - old_share 0.45; 16384-layout banks every 4800 steps; 1000 iterations; lr 2e-4 decaying from 600; std 0.12 -> 0.08; --compile.
  - Driver `runs/el/driver2.sh` (PID 39955, log runs/el/driver2.log):
    - re-measures el1a 1200 and hd1a 1200 on this code;
    - evaluates el2a at 250 / 500 / 750 / 1000 on ldl, hgate2, movers, mgate, everything2 (from 750 also old_hard, gen2 and the hard sets);
    - writes report_el2.md / FINAL_el2 against el1a 1200;
    - renders clips into media/elements_<pick>_<date>/ and copies them to main with cp -n.
- Clip of el1a 900 on the loop-de-loop: media/ldl_el1a_900_20261225/ (success course 7, real time and 0.5x; failure and base clips
  follow when the render finishes), cp -n to the main repo.

## 25 Dec 2026, 00:50-01:20: actor motion inputs, el3a (coordinator's decision)

- **Decision (coordinator, 25 Dec):** the teacher's actor sees motion. The critic-only rule was the brief, not the owner's; the teacher
  is privileged anyway.
  - **Students must later infer motion from the camera and their GRU.** No student change now. A student distilled from el3a gets
    the motion labels through the teacher's actions only.
  - `scripts/distill.py` must give the teacher env the checkpoint's env_overrides; `policies.env_overrides` now carries
    actor_motion. Check this before distilling.
- **`EnvCfg.actor_motion`** (dronerl/env.py): 24 columns appended at the END of the actor observation, body frame, m/s / 5, clamped to
  +-2, after raw_from so RunningNorm passes them through un-normalised. That matters because they are 0 on static courses, and
  normalising constant-zero obstacle features once stalled the curriculum.
  - The velocities of the next two gates (sliding gates; 0 past the finish).
  - The velocities of the 6 obstacle slots of the window (cylinders then boxes; 0 when static or off; bobbing blocks vertical;
    zeroed when obst_obs is off).
  - Unchanged: the critic layout (it already has priv_obst_vel / priv_gate_vel), every existing column (ObstacleEncoder
    obs[:, 38:50], bc.py MOTOR_HIST, raw_from).
  - On resume, ppo.graft_wider_inputs zero-initialises the new actor input columns: identical actions at iteration 0.
- Tests (tests/test_elements.py, 539 tests pass in total):
  - the columns equal finite differences of the gate positions and the closed-form velocity of a moving cylinder;
  - on static courses, actor_motion on vs off gives bit-identical simulation, rewards, done flags, critic input and old actor
    columns, and the new columns are zero;
  - a checkpoint grafted onto the wider actor gives identical actions even for non-zero motion inputs;
  - masked resets stay bit-identical and step/observe stay free of GPU syncs with the flag on.
- **el3a** on the M1 Max (~/drone-ai-remote/elements2, runs/el3a/launch.sh waits for el1b PID 59220, then runs runs/el3a/cmd.sh):
  - from el1a 1200 (el2a not ready), actor_motion on;
  - horizontal gates version 2 ramped 0 -> 0.3 over 400 iterations;
  - sliding gates 0.4 (el1a 0.3), bobbing 0.35 (0.3), moving in plan 0.25 (0.15), loop-de-loop 0.3, old_share 0.45;
  - 16384-layout banks every 4800 steps, 1000 iterations, seed 171, --compile.
- Studio driver `runs/el/driver3.sh` (PID 43533, log runs/el/driver3.log):
  - copies el3a's checkpoints back and evaluates them on the Studio with the same sets, seeds and evals file as el2a, against
    el1a 1200 measured on this code (pass rule as usual);
  - re-runs the failure breakdown (sliding-gate pass %, lagging hits, mover "moved into it") for el1a 1200 vs el3a's pick, into
    results/elements/failures_v2.jsonl;
  - writes report_el3.md / FINAL_el3 and renders clips of el3a.
- **std 0.15 vs 0.12 in el2a:** a floor. PPOCfg.min_log_std = -1.9 (std 0.15). train.py raises max_log_std to at least the reset
  value but leaves the floor, so the first update clamps the reset 0.12 up to 0.15. Once the decay starts (iteration 600) the floor
  follows max_log_std - 0.3 and the std anneals to 0.08. Fine for el2a and el3a (both start at 0.15 in effect); el1a behaved the same.
- 01:25: driver2 / driver3 restarted: they waited for ckpt_00250, which --save-every 100 never writes; now 300 / 600 / 800 / 1000 (full evaluation from 800).

## 25 Dec 2026 03:15-03:40 AEDT: hgate diagnosis, horizontal-gate shaping test, el2c / el3c consolidation (elements2)

- **Which horizontal-gate set the reports use:** report_el2.md / report_el3.md are written with `elem_report.py --v2` from evaluations on
  `hgate2` / `everything2` (driver2 and driver3 SETS = "ldl hgate2 movers mgate everything2"). The el1a 1200 base row there was re-measured
  on those sets by driver2. So the columns already show the fixed generator (v2). No re-evaluation needed. The old report.md (el1) used v1.
- **Diagnosis (scripts/hgate_diag.py, el2a 1000, hgate2, seed 11, Studio; results/elements/hgate_diag.jsonl):**
  - 501 horizontal gates reached (477 climbing), 66 passed (all climbing);
  - failures: HIT_GATE 406, MISSED_GATE 18, HIT_CYLINDER 11. The drone stops at the frame: median 0.17 m before the plane,
    1.16 m off the centre in the opening plane (the opening half-width is 0.76 m), so it hits the near frame edge;
  - speed at 1.5 m (plan) from the gate: median 17.9 m/s on failures, 15.4 m/s on passes, against a feasible sqrt(3 g r) of 7.7-8.0 m/s.
    97.5 % of failures and all passes are faster than that at 3 m: **it does not brake at all**;
  - climb angle of the velocity at 1.5 m: 10.8 deg on failures, 16 deg on passes (90 = vertical); max body pitch-up within 3 m: -22 deg
    on failures (nose still down), +13 deg on passes. **It barely tries to pull up.** It flies a shallow ramp and the few passes are
    flights that clip through the opening at a slant;
  - so the policy treats a horizontal gate like an upright gate a bit higher up. The progress reward pulls it straight at the centre, and
    the dive waypoint (dive_wp 0.6 m before the opening) is too close to force a vertical final approach at 17 m/s.
- **Fix chosen: shaping (no generator change).**
  - `EnvCfg.hg_wp` (m): on horizontal gates the progress target is first a point hg_wp before the opening on its pass axis (under a
    climbing gate), accepted within `hg_wp_tol`, then the gate. This reuses the telescoping dive-waypoint machinery (_dive_target),
    now also on a horizontal first gate (leg 0 starts at start_pos).
  - `EnvCfg.k_hg_align`: on a horizontal-gate pass, k * max(0, cos(velocity, pass direction)) (1 for a vertical pass).
  - Both are 0 by default, so existing runs are bit-identical.
  - Tests (tests/test_elements.py): the waypoint position on the axis with switching at the tolerance and off = dive_wp; the bonus
    equal to k * vz / |v| for two pass velocities (independent of the env: computed from the velocity after the step); the no-sync and
    masked-reset tests run with both on.
  - Why not a slower curriculum: speed is not limited by the course; a larger radius alone would not stop the drone ramping at 17 m/s.
- **hgt0 / hgt1** (Studio, beside el2c; the M1 Max has el3c): 300 iterations from el2a 1000, 2048 envs, horizontal gates on 0.5 of
  courses from the start, old_share 0.45, std 0.15, no decay, seeds 180/181.
  - hgt1 adds hg_wp 1.2, hg_wp_tol 0.5, k_hg_align 15. hgt0 is the equal-length control.
  - Commands: runs/hgt0/cmd.sh, runs/hgt1/cmd.sh.
- **el2c** (Studio, PID 56721, runs/el2c/cmd.sh): consolidation of el2a 1000 (fs2a / sp1e / hd1c recipe).
  - old_share 0.6, lr 1.5e-4 decaying from iteration 100, std 0.12 -> 0.08 (the floor follows from 100), no ramp.
  - Shares: ldl 0.2, horizontal gates 0.15, bobbing 0.2, sliding 0.2, moving 0.1, mloop 0.15, hairpin 0.12, long 0.2, pl3 0.35.
  - 16384 banks every 4800 steps, 600 iterations, seed 162, --compile. ~1.9 s/iteration.
- **el3c** (M1 Max, ~/drone-ai-remote/elements2/runs/el3c/cmd.sh): consolidation of el3a 1000 with actor_motion=1.
  - Same recipe, but sliding gates 0.3, bobbing 0.3, moving 0.25. ~3.6 s/iteration.
- **Driver4** (runs/el/driver4.sh, log driver4.log):
  - copies el3c back;
  - evaluates el2c / el3c at 200 / 400 / 600 in full (elements, old_hard + gen2, hard sets);
  - evaluates hgt0 / hgt1 at 100 / 200 (hgate2, everything2) and in full at 300 (plus ldl, old_hard + gen2, hgate_diag);
  - writes report_el4.md (el2c / el3c vs el1a 1200), report_hgt.md (vs el2a 1000), the failure breakdown of both picks
    (results/elements/failures_v4.jsonl), and clips of the passing pick(s).
- **Media bug:** elem_media.py crashed on the movers set (it read a missing `cyl_v`). So media/elements_el2a_1000_20261225 has only ldl /
  hgate2 / mgate, and el3a 800 only mgate; neither was copied to main. Fixed (uses cyl_mv / box_mv). runs/el/media_fix.sh renders the
  missing sets into the same folders with a second index (clips_2.jsonl / README_2.md; README.md written from the logs), then cp -n to main.
- Note: the compiled renderer fails to build its Metal kernel on this torch (render.py falls back to eager, ~35x slower); that is why
  clips take ~10 min each.
- **Branch decision:** `elements-perf2` (worktree elements2) stays the line. `elements` (96f5311) is left as the record of the el1 code
  and evaluation path (el1a 1200 was judged on it) instead of being fast-forwarded. It is an ancestor of elements-perf2, so it can be
  fast-forwarded at merge time without conflicts.
- 03:45: **renders moved to the M1 Pro** (coordinator: it is free; Studio and M1 Max stay on training).
  - Set up ~/drone-ai-remote/elements2 there: git archive of elements-perf2 plus the checkpoints needed; .venv -> ../hard_media/.venv
    (torch 2.15.0); hgate / actor-motion tests pass there.
  - Every render takes ~/drone-ai-remote/.m1pro_lock (mkdir lock), through runs/el/m1pro_media.sh (clips pulled back with
    --ignore-existing, cp -n to main). No bank builds there, so TrackCfg.sample_chunk is not needed.
  - Stopped the shells of driver4, media_fix.sh and reel.sh; their running children were left to finish.
    - driver4b (runs/el/driver4b.sh): marks driver4's last evaluation (hgt1 100) done, keeps all evaluations on the Studio, and sends
      the pick clips and the reel (runs/el/reel2.sh, joined on the M1 Pro) there.
    - media_fix2.sh: el2a's missing sets finish on the Studio (its last set was already running); el3a 800's (movers, hgate2, ldl)
      render on the M1 Pro.
## 25 Dec 2026 ~04:10 AEDT: chase-view drone in the Metal renderer (video clips ~35x slow on elements2)

Bug report (elements agent, elements2 videos2.log): `compiled renderer failed ... SyntaxError: failed to compile` (an inductor-
generated Metal kernel), then the eager path for the rest of each clip. Cause: fastrender.supported() sent every render with the
drone drawn (video.py chase view) to the PyTorch renderer; at 1280x720 x 4 frames that goes through torch.compile, which on this
torch fails to build for some scenes (inductor's MPS codegen; it builds for others, but compiling a 32-gate numbered/tilted
scene took >10 min before I stopped it). The FPV inset was already on the Metal kernel. (Separately, elements2's elem_media.py
crashed on `st.cyl_v`, its own script; fixed there in "elem_media movers fix".)
Fix: the drone (two arms, body, nose, four rotor discs) and its ground contact shadow ported into the Metal kernel, same
operations and order as render._trace. Only `marks` (rainbow sign) courses still use the PyTorch path.
- Equality: test_metal_renderer_draws_the_drone_like_pytorch (two-gate and numbered long courses, cameras 0.5-1.5 m behind
  drones in random attitudes, half of them low so the shadow shows; drone+shadow cover ~5 % of pixels): uint8 images identical
  to the eager PyTorch renderer (0 pixels differ), depth equal. test_metal_renderer_falls_back_for_marks replaces the old
  drone-fallback test.
- Speed (Studio, shared): 1280x720 chase frame, 2x2 supersampled: Metal 4 ms (12-gate numbered) / 9 ms (32 gates, tilt, LEDs),
  torch.compile 81 ms where it builds, eager 1899 ms. scripts/replay.py, 6-gate long course, 16 episodes + clip: 24 s total.
- 04:10: **merged perf 9b6b3ca** into elements-perf2 (d25eb7d; the Metal renderer now draws the chase-view drone and its shadow, so
  clips no longer fall back to the ~35x slower path; LOG.md conflict resolved by keeping both sections).
  - The M1 Pro copy was updated (fastrender.py md5 equal to here; test_fused drone/marks tests pass there).
  - The slow renders were stopped and redone fast on the M1 Pro by runs/el/media_fix3.sh:
    - el3a 800: movers was already done; hgate2 + ldl were left, and rendered in ~3 min instead of ~1 h;
    - el2a 1000: everything2 had only its success clip.
  - My stale M1 Pro lock (left when the killed render's shell died) was removed.
  - reel2.sh now waits for media_fix3. Full suite after the merge: 544 passed.
- ~04:20: **hgt0 / hgt1 results** (Studio, seeds 11/12; base el2a 1000).

  | | hgate2 climb pass | hgate2 set % | everything2 % / hgate rate | ldl % | old_hard | gen2 |
  |---|---|---|---|---|---|---|
  | el2a 1000 | 13.2 | 0.7 | 50.8 / 9.9 | 70.1 | 87.35 | 83.3 |
  | hgt0 300 (control) | 8.2 | 0.8 | 42.0 / 9.1 | 60.9 | 80.55 | 73.0 |
  | hgt1 300 (waypoint + align) | 14.9 | 1.2 | 42.2 / 16.1 | 58.5 | 80.35 | 75.45 |

  - The shaping helps somewhat: horizontal-gate rate 14-16 % vs 8-9 % for the equal-length control.
  - The behaviour is unchanged, though. In hgate_diag (hgt1 300) the drone is still at a median 17.8 m/s at 1.5 m on failures, the climb
    is 10.8 deg, nose-down 20 deg, and frame hits are 389 of 420 failures.
  - Both short arms forgot a lot (old_hard -7, gen2 -8 to -10): horizontal gates on 0.5 of courses, std 0.15, no decay, 2048 envs.
    That is fine for a test arm; anything kept would need consolidation.
  - Cause of the speed: the arm's r_gate_fast = 60 with gate_tau 1 s pays heavily for rushing every leg. Braking from 17 to 8 m/s costs
    gate bonus, and the pass bonus (15) is small next to it.
- **New terms** (dronerl/env.py; off by default, so runs without them are bit-identical):
  - `hg_flat_fast`: the r_gate_fast bonus is paid in full, with no time decay, on horizontal gates;
  - `k_hg_speed` / `hg_vcap` / `hg_brake_dist`: a per-step penalty k * max(0, speed - vcap) while the next gate is horizontal and
    within hg_brake_dist (plan).
  - Tests: the penalty equals the excess over the cap near the gate and is 0 beyond the distance; flat_fast changes the bonus by
    exactly 60 (1 - 1/e) for a pass 1 s into the leg; the no-sync / masked-reset tests run with both on. Full suite: 546 passed.
- **hgt2** (M1 Max, now free: el3c finished 600): hgt1 plus hg_flat_fast plus k_hg_speed 0.2 above 8 m/s within 4 m; same base,
  shares, envs and seed as hgt1. runs/hgt2/cmd.sh; Studio driver runs/el/driver5.sh evaluates it like hgt0 / hgt1.
- el2c and el3c both finished 600 iterations; driver4b is evaluating them on the Studio (200 / 400 / 600).
- 04:56: **report_el4 (first pass): el2c 600 PASSES** (Studio, seeds 11/12, against el1a 1200).
  - Rule: old_hard 87.9 vs 89.7 and gen2 84.5 vs 84.2, both within 2.
  - everything2 51.7 % (base 50.0), ldl set 71.4 / completion 87.7, mgate 53.8 / gate rate 87.5, movers 71.1 (71.9), hard 60.1
    (57.5), multi-loop 94.7, hairpin 89.2.
  - Horizontal gates: climb 10.6 % (base 4.9).
  - el2c 200 / 400 fail (old_hard 86.7 / 84.9). The consolidation dipped before recovering at 600.
  - el3c 200 passes (old_hard 88.0, gen2 83.0; mgate 56.0 / gate rate 88.8, movers 69.5, ldl set 66.8).
- **Driver bug:** driver4/4b copied el3c's checkpoints back only while el3c was running, so 400 / 600 (it had already finished) were
  never evaluated.
  - driver4b was stopped after it started the el2c 600 render on the M1 Pro (left running).
  - runs/el/driver6.sh evaluates el3c 400 / 600, rewrites report_el4, re-runs the failure breakdown (el2c 600 vs el3c's pick), renders
    el3c's pick if it passes, then joins the reel.
- Failure breakdown, seed 11:
  - el2c 600 mgate: sideways lagging hits 83 (el1a 84);
  - el3c 200 mgate: 75;
  - el2c 600 movers: 72.1 % success, moving cylinder "moved into it" 19.
- 05:30: **el2c vs el3c (Studio, seeds 11/12, base el1a 1200): el2c 600 is the line's base.**

  | | everything2 | ldl set / completion | hard / mloop / hairpin | mgate set / gate rate | movers | old_hard | gen2 | pass |
  |---|---|---|---|---|---|---|---|---|
  | el1a 1200 | 50.0 | 70.5 / 87.2 | 57.5 / 86.6 / 88.4 | 53.0 / 87.1 | 71.9 | 89.7 | 84.2 | base |
  | el2c 600 | 51.7 | 71.4 / 87.7 | 60.1 / 94.7 / 89.2 | 53.8 / 87.5 | 71.1 | 87.9 | 84.5 | yes |
  | el3c 600 | 51.2 | 71.5 / 88.7 | 56.6 / 85.3 / 93.3 | 58.1 / 89.7 | 70.1 | 89.1 | 82.9 | yes |

  - el3c passes and matches on ldl and is better on sliding gates (sideways lagging hits 65 vs 83, seed 11). But it is 3.5 under on hard
    (multi-loop 85 vs 95) and not better on movers (70.1 vs 71.1; moving cylinder "moved into it" 14 vs 19). By the coordinator's rule
    el2c stays the base. el3c 600 is kept as the motion-input candidate.
  - Clips:
    - media/elements_el2c_600_20261225/ and media/elements_el3c_600_20261225/ (M1 Pro, fast renderer);
    - media/elements_el2a_1000_20261225/, media/elements_el3a_800_20261225/ completed (second index README_2.md);
    - media/hgate_failures_el2a_1000_20261225/.
    All are copied with cp -n to main.
  - **Daily reel:** media/daily_reel/reel_20261225.mp4 (17 clips, joined on the M1 Pro) + README_20261225.md, in main.
- **hgt2 (braking terms) did not change the approach.**
  - Horizontal-gate climb rate 14.2 % (hgt1 14.9, hgt0 8.2).
  - Median speed at 1.5 m on failures 17.6 m/s (hgt1 17.8).
  - old_hard 83.3, gen2 75.2.
  - Why: the penalty zone (4 m plan) starts too late. Braking 17 -> 8 m/s in 4 m needs ~28 m/s^2 while also pulling up, so
    the penalty is unavoidable once inside it and gives no useful gradient. The approach waypoint and the bonus raise the pass rate
    a little, through slanted passes at ~16 m/s, not vertical ones.
  - Candidate next steps (not started; coordinator's call):
    1. a braking zone of ~10-12 m with a speed target that ramps down along the approach;
    2. a horizontal-gate warm-up: episodes that start 8-15 m before a horizontal gate at 6-10 m/s (mid_start-style), so the vertical
       pull-up is learned at a feasible speed before the full-speed approach;
    3. reconsider the feasibility model: passes happen at 15-16 m/s at ~16 deg, so a slanted pass is possible but tight
       (the pass rule only checks the crossing). The generator's quarter-circle rise may be the wrong target.

## 25 Dec 2026 05:30-06:00 AEDT: next round (coordinator): hgt3 -> hgt3c, el3d, movers check

- **el3d** (M1 Max, ~/drone-ai-remote/elements2/runs/el3d/cmd.sh, started ~05:31): from el3c 600, actor_motion on, consolidation recipe,
  600 iterations, seed 173.
  - Shares: mloop 0.3 / hairpin 0.25 (el3c 0.15 / 0.12), sliding 0.3, bobbing 0.3, moving 0.25, ldl 0.2, horizontal gates 0.15.
  - Goal: hard / multi-loop back to el2c's level while keeping the sliding-gate gains.
  - Base rule: passes against el2c 600, >= on hard and ldl, better on mgate and movers.
- **Horizontal-gate terms, round 3** (dronerl/env.py, off by default):
  - `hg_vramp`: the braking cap becomes hg_vcap + hg_vramp * d (d = 3D distance to the gate, a ramp down to the cap at the gate,
    always satisfiable). The braking distance is now 3D (hgt2 used plan distance).
  - `hg_start` / `hg_start_dist` / `hg_start_speed`: warm-up resets 8-15 m before the course's first horizontal gate, on the plan line
    from the gate before (at most lead-in - 1 m), at that gate's height, level, 6-10 m/s, with the gate as the next one.
    They use the uncompiled reset path, like dive_start.
  - train.py `--hg-start-end`: hg_start decays linearly to this share over the run. train_arm.sh gained EXTRA_ARGS.
  - Tests (full suite 548 passed): the ramp penalty is k (|v| - (vcap + d)) and 0 under the ramp; warm-up starts lie on the approach line with distance and
    speed in range and next gate 1, and off by default. The no-sync / masked-reset tests run with the ramp on.
  - **Feasibility relaxation:** no rule change is needed, because the pass rule (whole sphere inside the opening at the plane crossing,
    swept frame collision) already accepts slanted passes; hgt1/2 passed at ~16 m/s and ~16 deg. So the ramp ends at hg_vcap 10 m/s,
    not the quarter-turn 8.
- **hgt3** (Studio, runs/hgt3/cmd.sh, started 05:33): from el2c 600.
  - hg_start 0.3 -> 0.1; ramp k_hg_speed 0.2 above 10 + 0.8 d within 12 m; hg_flat_fast; hg_wp 1.2; k_hg_align 15.
  - Horizontal gates on 0.25 of courses (was 0.5), old_share 0.5, 4096 envs, 500 iterations, seed 191.
  - Then **hgt3c** (runs/hgt3c/cmd.sh): consolidation from hgt3 500, old_share 0.6, decay, hg_start 0.1, horizontal gates 0.2,
    500 iterations. Launched automatically by driver7.
- **driver7** (runs/el/driver7.sh, log driver7.log):
  - evaluates hgt3 (300 horizontal-gate sets, 500 full + hgate_diag), launches hgt3c and evaluates it (200 / 400 / 500 full);
  - copies el3d back on every pass (the driver4 bug) and evaluates it (200 / 400 / 600 full);
  - writes report_hgt3.md / report_el3d.md against el2c 600, picks7 with the el3d base rule (BASE_el3d marker), and the failure
    breakdown el2c 600 vs the el3d pick;
  - renders clips of the passing picks on the M1 Pro.
- **Movers check** (scripts/movers_diag.py, el2c 600, movers set seed 11, M1 Pro; results/elements/movers_diag.json):
  - **The movers courses are denser:** 4.34 obstacles per gate, against 3.33 for everything2 and 3.26 for hard (and 4.37 for mgate,
    built the same way).
  - Obstacle hits: 54 static of 106, then moving cylinders 38, bobbing / moving boxes 14.
  - Static hits are not caused by dodging movers. 85 % are on legs with a mover, but 82.5 % of all legs flown have one. None is the
    next leg's obstacle.
  - They are not detours either. At the hit the drone is a median 0.55 m off the reference route (the usual line is 0.17 m off);
    only 9 % are more than 1 m off (12 % of all flight steps are).
  - They happen mid-leg (median leg fraction 0.56): the drone clips an obstacle beside its line.
  - The same density without any movers (the mgate set) gives twice as many static-obstacle crashes per course (110 vs 54 per 512
    flights), so the movers do not make static hits worse; the density does.
  - No cheap fix: it is the set's density. Movers success should be compared with mgate's, or with a density-matched static set.
- 07:10: **hgt3 / hgt3c / el3d results** (Studio, seeds 11/12, base el2c 600: old_hard 87.9, gen2 84.5, hgate2 climb 10.6 %):

  | | hgate2 climb / dive | everything2 | ldl set | mgate | movers | hard / mloop | old_hard | gen2 | pass |
  |---|---|---|---|---|---|---|---|---|---|
  | hgt3 500 | 10.0 / 3.8 | 44.7 | 60.1 | 47.6 | 64.2 | 50.1 / 91.3 | 84.5 | 76.9 | no |
  | hgt3c 200 | 15.6 / 0.0 | 47.1 | 66.8 | 54.1 | 66.0 | 53.0 / 87.5 | 87.0 | 77.6 | no |
  | hgt3c 500 | 11.0 / 3.6 | 50.1 | 69.2 | 54.0 | 69.7 | 57.0 / 92.1 | 88.4 | 80.3 | no (gen2) |
  | el3d 600 | 8.7 / 6.2 | 49.1 | 68.7 | 54.6 | 67.9 | 56.4 / 92.7 | 85.3 | 80.9 | no (both) |

  - **hgt3 did not move horizontal gates:**
    - hgate_diag (hgt3 / hgt3c 500): still ~17.5 m/s at 1.5 m on failures, climb ~11 deg, frame hits ~370-400 of ~440 failures.
    - New check, scripts/hgate_warm_eval.py (results/elements/hgate_warm.jsonl): every hgate2 course started from a warm-up start
      (8-15 m before the gate at 6-10 m/s). Pass rate: el2c 7.0 %, hgt3 9.0 %, hgt3c 5.1 %, and the drone is back at ~15.7 m/s
      by 1.5 m from the gate. **It speeds up again even when started slow.**
    - The shaping is active: same-action rollouts with vs without the terms differ by -16 reward per flight on average (down to
      -116). So the terms work but the policy does not find the manoeuvre: braking alone does not save it, so it does not pay.
  - **el3d:** recovering but not there yet (old_hard 83.1 -> 82.1 -> 85.3, gen2 78.1 -> 80.9 at 200/400/600). Multi-loop is back
    (92.7 vs el2c 94.7, el3c 85.3), mgate 54.6 (el2c 53.8), movers 67.9 (71.1). Not the base.
- **Next (launched 07:10, machines kept busy):**
  - **hgt4** (Studio, runs/hgt4/cmd.sh): a different line through the gate.
    - Why: the pass rule accepts slanted passes. At the policy's 11 deg climb, a 0.1 m height error moves the crossing 0.6 m
      along, which is why it hits the near frame bar; a steeper straight line is more forgiving.
    - New `EnvCfg.hg_wp_angle`: the approach waypoint lies hg_wp back along a line through the opening's centre at this angle.
      90 = the old vertical waypoint, so existing runs are bit-identical. Test: the waypoint position for 35 deg.
    - hgt4 settings: hg_wp 3 m at 35 deg (tolerance 1 m); no braking ramp; no vertical bonus; full gate bonus; warm-up starts
      0.2 -> 0.05; std 0.2; horizontal gates 0.25; 400 iterations.
    - driver8 launches hgt4c (consolidation, 500 iterations) only if hgt4 400 reaches >= 20 % climb pass.
  - **el3e** (M1 Max, runs/el3e/cmd.sh): polish of el3d 600 (old_share 0.7, lr 1e-4 decaying from 50, std 0.1 -> 0.07,
    el3d's shares, 400 iterations).
  - driver8 (runs/el/driver8.sh) evaluates both and applies the el3e base rule against el2c 600.
- ~07:30: **M1 Pro put to work** (coordinator: a second horizontal-gate arm beside hgt4).
  - **hgt5**: idea A, a 60 deg approach line (hg_wp 2.5 m back on a 60 deg line through the opening). Otherwise as hgt4: no braking,
    no vertical bonus, full gate bonus, warm-up starts 0.2 -> 0.05, std 0.2, horizontal gates 0.25, old_share 0.5, 400 iterations.
  - Laptop settings: 2048 envs, 4096-layout banks, sample_chunk 256, --max-rss-gb 13. Seed 195. Runs from runs/hgt5/cmd.sh in
    ~/drone-ai-remote/elements2 under the M1 Pro lock; ~3.7 s/iteration, 58 % memory free.
  - Why A over B (a "slow zone" observation / curriculum): A needs no new input, so no graft and nothing extra for students. With hgt4's
    35 deg it gives two points on the slant (steeper = more height tolerance at the crossing but a sharper pull-up). B's curriculum half
    is close to the warm-up starts that hgt3 showed do not change the approach.
  - Ported TrackCfg.sample_chunk from tilt2 4fff44f (default 1024 = unchanged). train_arm.sh gained EXTRA_TRACK and RSS.
  - runs/el/m1pro_round.sh: hgt5, pulling its checkpoints back every 5 min; then el2c 600 progress clips (ldl, mgate, movers =
    moving + bobbing blocks, hairpin) into media/progress_el2c_600_20261226/ for the 26 Dec reel, cp -n to main. elem_media gained
    hairpin / mloop / hard titles.
  - driver9 evaluates hgt5 on the Studio (200: horizontal-gate sets; 400: full + hgate_diag + hgate_warm_eval) -> report_hgt5.md
    (hgt4 + hgt5 vs el2c 600). driver8 is unchanged.
- 08:05: **hgt4 / hgt5 / el3e results** (Studio, seeds 11/12, base el2c 600):

  | | hgate2 climb / dive | warm-start pass | speed at 1.5 m (fail) / climb deg | everything2 | old_hard | gen2 |
  |---|---|---|---|---|---|---|
  | el2c 600 | 10.6 / 3.8 | 7.0 | 17.9 / 10.8 (el2a) | 51.7 | 87.9 | 84.5 |
  | hgt4 400 (35 deg line) | 11.7 / 2.1 | 13.1 | 18.0 / 10.4 | 43.5 | 84.9 | 77.5 |
  | hgt5 400 (60 deg line, M1 Pro) | 10.4 / 2.2 | 7.8 | 17.3 / 11.0 | 39.7 | 77.3 | 75.2 |
  | el3e 200 | 9.4 / 5.8 | - | - | 50.6 | 87.1 | 80.6 (fails) |

  - **Neither slanted line changed the approach.** It is still ~17-18 m/s with an ~11 deg climb at 1.5 m and ~390 frame hits per ~430
    failures. hgt4 400's climb pass is 11.7 %, below driver8's 20 % gate, so hgt4c was not launched.
  - Five reward / start variants (hgt1-5) have now left the approach behaviour unchanged.
  - el3e 400 was missed by driver8: el3e finished between the copy and the "still running" check (the same race as before).
    It is being evaluated by hand (runs/el/el3e400.log).
  - The el2c 600 progress clips for the 26 Dec reel are done (M1 Pro): media/progress_el2c_600_20261226/ (ldl, mgate, movers,
    hairpin; cp -n to main).
- **Probes** (08:05, all three machines; each is a feasibility test, not a candidate): can the policy change its approach at all under
  heavy exposure?
  - Common settings: horizontal gates on 0.9 of generator courses, up to 3 per course (hg_gates 0.6, hg_max 3), old_share 0.1,
    other elements 0.05, warm-up starts 0.3 -> 0.1, std 0.25, 500 iterations, all from el2c 600.
  - **hgt6** (Studio): 35 deg line (hg_wp 3, tolerance 1).
  - **hgt7** (M1 Max): hgt3's terms (vertical waypoint, vertical-pass bonus, braking ramp).
  - **hgt8** (M1 Pro, 2048 envs, sample_chunk 256): 35 deg line plus larger turns, hg_rise 2.4-3.0 m (the easy end of a radius
    curriculum; the ceiling allows ~3 m).
  - **driver10** copies the remote runs back with no race (a run counts as done only with its ckpt_00500 here, or after a final
    copy). It evaluates 300 (horizontal-gate sets) and 500 (+ ldl, old_hard / gen2, hgate_diag, warm-start pass) and writes
    report_probe.md.
  - If none of them moves the climb pass, the approach is beyond what fine-tuning finds with this reward, and the next step is
    demonstrations: a scripted horizontal-gate controller (dronerl/pilot.py style) as a behaviour-cloning teacher, or human RC
    flights.
- 08:10: el3e 400 (evaluated by hand): old_hard 85.5, gen2 77.7, mloop 95.6, mgate 54.6, movers 67.9: fails. el3e 200 (gen2 80.6) stays
  the best of the motion-input line; el2c 600 stays the base.
- **Scripted horizontal-gate pilot** (coordinator, in parallel with the probes; dronerl/pilot.py `HGatePilot`):
  - It flies the obstacle-aware route between gates like RoutePilot, but a horizontal gate is flown as the generator built it:
    level at the approach height to the turn start r before the gate (r = its rise, coursegen.hgate_geometry), a quarter circle of
    radius r into the vertical pass, a quarter circle out to the exit level, then on.
  - The arc that curves over the top (a climb's exit, a dive's entry) is flown "free" (thrust may point down, heading held), as in the
    loop code, because a quad cannot pull downwards.
  - segment=True plans from the drone's state at reset (warm-up starts) through the gate, its exit and the gate after it.
  - plan() gained v_start (in-flight starts). Its speed passes are now running minima of v^2 - 2 a ds i: the same result as the old
    loops (checked against them), ~100x faster.
  - **Flyability** (scripts/hgate_pilot_eval.py, hgate2 set, 512 courses, warm-up starts 8-15 m before the first horizontal gate at
    6-10 m/s, Studio MPS; results/elements/hgate_pilot.jsonl):

    | difficulty | horizontal gate pass | climbs (487) | dives (25) | next gate | peak thrust (median / max) | thrust-saturated steps | rate-saturated steps |
    |---|---|---|---|---|---|---|---|
    | 0 (nominal, no wind) | 75.6 % | 75.6 % | 76 % | 52.3 % | 6.1 / 8.0 g | 1.9 % | 0 % |
    | 1 (full randomisation) | 72.1 % | 72.3 % | 68 % | 42.8 % | 6.5 / 9.1 g | 2.8 % | 0 % |

    - Both climbs and dives clear the 60 % bar.
    - The manoeuvre itself almost never fails: only 2-4 HIT_GATE. The failures are obstacles (HIT_CYLINDER 91-104, HIT_BOX 31-34):
      the arcs and warm-start lines ignore obstacles near the gate.
    - Thrust stays within the battery's maximum by construction (commands are clamped; ~2-3 % of steps ask for full thrust) and the
      rates are never saturated.
    - From the same starts the learned policies pass 5-13 %, so the gates are flyable and the policy, not the course, is the limit.
  - Tests (tests/test_hgate_pilot.py, 6, independent):
    - the arcs are quarter circles of radius r about G -+ r f, from the turn start to the exit;
    - the vectorised speed passes equal the step-by-step loops;
    - plan starts at v_start and ends at rest;
    - flight tests on hand-built courses: a climb and a dive, from a warm-up start at nominal physics, pass the horizontal gate and the
      next gate by the env's own pass rule, without crashing.
  - **Ready as a teacher:** scripts/record_hgate_demos.py writes version-2 flight files (dronerl/flights.py), validated on save, for
    train.py --demos / --demo-starts / --bc-coef. Courses are drawn like hgate2 from other seeds (3100+, test set 2056), keeping flights
    that pass the horizontal gate.
    - Checked: replaying the recorded commands at level 0 reproduces the positions exactly (max error 0.0) and the outcome, and
      flights.observations() rebuilds the observations.
    - Recorded: runs/hgate_demos/d05/, 1743 of 2048 flights kept (85 % passed the horizontal gate), difficulty 0.5, seeds 3100-3103.
  - Full suite: 555 passed.
- 08:45: **The probes break through.** hgate2 climb pass (Studio, seeds 11/12): hgt6 (35 deg line) 63.2 % at 300 and 72.7 % at 500;
  hgt7 (vertical waypoint + braking) 63.1 % at 300; hgt8 (larger turns in training) 38.9 % at 300 on the standard set.
  el2c 600: 10.6 %; hgt1-5: 10-16 %.
  - So the manoeuvre is learnable by fine-tuning. hgt1-5 had too little of it: horizontal gates on 0.25-0.5 of generator courses,
    with old_share 0.45-0.5 and hg_gates 0.3, against 0.9, 0.1 and 0.6 here. The 500 evaluations (forgetting, warm-start pass,
    approach speed) follow in report_probe.md.
- ~09:20: **Probe results at 500 (report_probe.md): all three forget too much.**
  - hgt7 500: climb 79.1 %, warm-start pass 68.8 %, ldl 77.4; but old_hard 77.8 and gen2 71.4 (el2c: 87.9 / 84.5).
  - hgt6 500: climb 72.7 %, old_hard 66.0, gen2 61.9.
  - hgt8 500: climb 48.7 %, old_hard 78.9, gen2 73.8.
  - Dives are 0 % everywhere (the set has only 25 dive gates).
- Consolidations of hgt7 500 (hgt3c recipe: lr 1.5e-4 decaying from 100, std 0.12 -> 0.08, 500 iterations, hgt7's horizontal-gate
  terms with hg_start 0.1):
  - hgt7c: M1 Max, old_share 0.6, hg_share 0.25, hg_gates 0.6.
  - hgt7d: M1 Pro, old_share 0.7, hg_share 0.2, hg_gates 0.5; 2048 envs, sample_chunk 256; I hold the M1 Pro lock.
  - The Studio is busy with s2z (another agent), so only evaluations run there.
  - driver11 evaluates at 300/400/500 and writes report_consol.md; the M1 Max run ends ~12:30, the M1 Pro run later.
  - The scripted pilot with its d05 demonstrations is the fallback if neither consolidation passes.
- 11:40: **Consolidation results (report_consol.md): hgt7c 500 just misses.**
  - hgt7c 500: old_hard 88.9 (base 87.9) but gen2 81.9 (bar 82.5); climb 72.8 %; everything 52.7; ldl 89.3; mgate 88.5.
    Regressions: movers 65.4 (base 71.1), hard 53.3 (60.1), mloop 88.3 (94.7).
  - hgt7d (old_share 0.7) is worse: 85.5 / 77.8.
- Second consolidations from hgt7c 500, 400 iterations, lr 1e-4 decaying from 50, std 0.1 -> 0.08:
  - hgt7e: M1 Max, old_share 0.7.
  - hgt7f: M1 Pro, old_share 0.6 with the other element shares halved; I hold the lock.
  - driver12 writes report_consol2.md.
- 11:55: **The base rule for the hgt7 line is now wider (coordinator, for the owner's goals).**
  - Besides old_hard and gen2 within 2 points, movers, hard, mloop and hairpin must each stay within ~3 points of el2c 600
    (71.1 / 60.1 / 94.7 / 89.2).
  - hgt7c 500 misses this bar too: movers 65.4, hard 53.3, mloop 88.3 (hairpin 89.5 is fine).
  - Prepared: runs/hgt7g/cmd.sh, a third consolidation from the winner of hgt7e/f. It uses el2c's element shares exactly
    (mloop 0.15, hairpin 0.12, moving 0.1), and holds horizontal gates by imitating the scripted pilot's d05 flights
    (--bc-coef 0.05 falling to 0 at 400) plus 10 % demonstration starts.
  - hgt7f halved the mloop and hairpin shares, so it is likely to miss this bar.
  - When a teacher passes the full rule, a "STUDENT TEACHER:" line goes here.
- 12:15: hgt7g smoke test (256 envs, 2 iterations, Studio): 1743 d05 flights load, giving 490k demonstration-start states and
  490k imitation samples (weight 0.05). Ready to launch from the hgt7e/f winner.
- 13:25: **hgt7e 400 passes the full rule (old rule plus the owner-goal bar), Studio, seeds 11/12.**
  - Against el2c 600: old_hard 89.8 (87.9), gen2 83.0 (84.5, bar 82.5); movers 68.8 (71.1); hard 57.4 (60.1); mloop 92.3 (94.7);
    hairpin 89.5 (89.2); everything2 56.1 (51.7); ldl rate 91.4 (87.7); mgate 88.3 (87.5); horizontal-gate climb 72.6 % (10.6).
  - hgt7f (fewer elements) is worse on ldl and gen2. Per-gate time is 0.794 s (el2c 0.761).
  - It is probably as choppy as el2c (same rewards; chatter not measured here). Calmer, smoother follow-ups are below.
- **STUDENT TEACHER: elements2 runs/hgt7e/ckpt_00400.pt** (passes the full rule; adds horizontal gates, 72.6 % climb pass). It is not
  smoothed. If smoothness matters more than horizontal gates, wait for hgt7s (below), which has ct3b's calm and smooth terms on top.
- 13:40: **Calm and smooth teachers (student agent's findings; ct1b/ct2a/ct3b copied read-only to runs/ctx/).**
  - driver13 runs the full suite on ct1b, ct2a and ct3b 300 (report_calm.md).
  - Two runs make the horizontal-gate line calm and smooth (ct3b's terms: speed rewards off, k_near 1.5, near_clear 0.6, k_view 0.3,
    k_smooth 0.4, k_rate 0.001). Both imitate the d05 pilot flights to hold horizontal gates.
    - hgt7s: M1 Max, from hgt7e 400, consolidation mix (el2c shares), 300 iterations.
    - hgc1: M1 Pro, the hgt7 push (hg 0.9, old 0.1) on ct3b 300, 500 iterations; needs a consolidation after. I hold the M1 Pro lock.
  - driver14 evaluates both, measures chatter with the student agent's scripts/action_smoothness.py (copied), and writes report_calm2.md.
  - From now on, consolidations keep k_smooth ≥ 0.15 so students can learn from the teachers.
- 14:20: **Milestone clips for hgt7e 400** in media/hgate_solved_hgt7e_400_20261225/ (Studio, Metal, between evaluations; cp -n to main):
  - four full horizontal-gate courses (12/12 gates, each one el2c 600 failed, shown beside it) plus a typical failure;
  - no dive clip: no fully successful flight with a diving gate in 512 courses;
  - loop-de-loop, multi-loop and hairpin successes; a README with the numbers.
  - elem_media.py gained --successes N, --no-failures and a dive pick. These clips go in the 26 Dec reel.
- 14:35: report_consol2.md is done.
  - hgt7f 400 passes the old rule (88.9 / 82.9) but misses the owner-goal bar: hard 52.9 (bar ~57.1), mloop 87.7 (~91.7),
    ldl rate 82.6; climb 68.7 %.
  - Halving the element shares cost the elements, as expected. hgt7e 400 stays the base.
  - hgt7g is not needed for now: hgt7e passes the full rule.
- 14:50: **The calm teachers pass the full rule** (report_calm.md, Studio, seeds 11/12, ckpt_00300 copied from student-el):

  | | old_hard | gen2 | everything2 / s per gate | ldl rate | mgate | movers | hard / mloop / hairpin |
  |---|---|---|---|---|---|---|---|
  | el2c 600 | 87.9 | 84.5 | 51.7 / 0.761 | 87.7 | 53.8 | 71.1 | 60.1 / 94.7 / 89.2 |
  | ct1b | 95.7 | 89.4 | 56.1 / 0.784 | 86.2 | 63.5 | 75.8 | 67.8 / 97.8 / 91.8 |
  | ct2a | 95.1 | 90.5 | 58.9 / 0.824 | 92.2 | 63.1 | 77.4 | 70.9 / 97.3 / 91.3 |
  | ct3b | 93.6 | 87.2 | 54.3 / 0.777 | 84.5 | 58.6 | 72.9 | 63.1 / 98.4 / 90.9 |

  - ct3b is smooth (as smooth as sp1e by the student agent's measure) and only 2 % slower per gate, so it is the base for the next
    horizontal-gate push. ct2a has the best elements but is 8 % slower.
  - None of them flies horizontal gates (climb 12-15 %).
- **hgt7s failed:** hgt7e 400 plus ct3b's terms plus d05 imitation scored old_hard 83.7, gen2 77.0, movers 55.7, climb 60.1 % at 300.
  - Switching the rewards on a trained speed teacher costs much more than starting from a calm one.
  - Imitating the pilot may also hurt: hgc2 (M1 Max, 4096 envs) is hgc1 without imitation, to tell the two apart. driver15 evaluates it.
- 15:10: **hgc1 (ct3b plus the horizontal-gate push plus d05 imitation, M1 Pro)** at 500: climb 80.3 % (the best yet; hgt7 79.1),
  but it forgets more than hgt7 did: old_hard 76.4, gen2 59.4, movers 43.0, ldl 43.5; 0.902 s per gate.
  - hgc1c (M1 Pro, lock held) consolidates it: hgt7c recipe with ct3b's calm and smooth terms, no imitation, 500 iterations.
    driver16 evaluates at 300/400/500 and writes report_calm4.md.
  - hgc2 (no imitation) keeps running on the M1 Max as the comparison.
- The chatter step in driver14 failed (the copied action_smoothness.py needs student-el's elem_eval.load_any). Fixed with a
  teacher-only fallback and re-run for el2c, hgt7e, hgt7s, hgc1 and ct3b: results/elements/smoothness.jsonl.
- 15:30: **Chatter** (student agent's measure: mean per-step |delta action|, thrust / roll / pitch / yaw; level no-pole courses, seed 11,
  Studio; sp1e roll/pitch 0.047 / 0.038):
  - el2c 600: roll/pitch 0.118 / 0.102.
  - hgt7e 400: 0.118 / 0.117. It chatters as much as el2c; student teachers should prefer the smooth line.
  - hgt7s 300: 0.045 / 0.059.
  - hgc1 500: 0.024 / 0.032. The smoothest, and it kept smooth through the horizontal-gate push.
  - ct3b 300: 0.043 / 0.038.
  - So hgc1c (smooth, if it passes) should replace hgt7e as the student teacher.
- 15:45: **hgc2 (no imitation) reached only 42.0 % climb at 500, against hgc1's 80.3 %** (report_calm3.md). Imitating the scripted pilot
  is what carried the push.
  - hgc1d (M1 Max) is a second consolidation arm of hgc1 500 beside hgc1c: d05 imitation 0.02 -> 0 at 400, 5 % demonstration starts,
    old_share 0.65, el2c element shares, ct3b's calm and smooth terms, 500 iterations. driver17 evaluates it (full rule and chatter,
    report_calm5.md).
- 16:50: **hgc1d 500 passes the full rule and is smooth: the new base of the line** (report_calm5.md, Studio, seeds 11/12):

  | | el2c 600 | hgt7e 400 | hgc1c 500 | **hgc1d 500** |
  |---|---|---|---|---|
  | old_hard / gen2 | 87.9 / 84.5 | 89.8 / 83.0 | 94.1 / 85.0 | **94.5 / 87.0** |
  | movers / hard | 71.1 / 60.1 | 68.8 / 57.4 | 70.2 / 57.5 | **69.7 / 61.7** |
  | mloop / hairpin | 94.7 / 89.2 | 92.3 / 89.5 | 97.1 / 88.8 | **97.5 / 92.3** |
  | everything2 / s per gate | 51.7 / 0.761 | 56.1 / 0.794 | 57.9 / 0.852 | **61.0 / 0.837** |
  | ldl rate / mgate rate | 87.7 / 87.5 | 91.4 / 88.3 | 86.4 / 87.9 | **83.3 / 89.0** |
  | horizontal-gate climb / dive | 10.6 / 3.8 | 72.6 / 2.1 | 78.8 / 5.3 | **81.9 / 1.9** |
  | chatter roll / pitch (level) | 0.118 / 0.102 | 0.118 / 0.117 | 0.026 / 0.031 | **0.025 / 0.028** |

  - Cost: 10 % slower per gate than el2c (ct3b 2 %); ldl rate 83.3 (within 3 of el2c's 87.7). Dives are still unsolved.
  - Line: ct3b 300 (student agent) -> hgc1 (horizontal-gate push plus d05 imitation of the scripted pilot) -> hgc1d (consolidation,
    imitation 0.02).
- **STUDENT TEACHER: elements2 runs/hgc1d/ckpt_00500.pt** (passes the full rule, horizontal gates 81.9 % climb, smoother than sp1e).
  It replaces hgt7e 400.
- 17:30: **hgc1d 500 is the base** (coordinator). Three jobs:
  1. **Media:** media/hgc1d_500_20261225/ (horizontal gates beside el2c, plus ldl, mloop, hairpin, sliding gates, moving blocks) is
     rendering on the Studio. media_hgc1d_finish.sh writes the README, does the cp -n, then runs reel3.sh, which builds
     media/daily_reel/reel_20261226.mp4 from the el2c progress, hgt7e, hgc1d and s3d clips.
  2. **Speed:** hgs1 (M1 Max) is hgc1d 500 with the speed rewards half back on (r_gate_fast 30, r_lap_fast 25, r_time 0.02, k_near 1.0,
     near_clear 0.45), k_smooth 0.4 kept, d05 imitation 0.02, 400 iterations. driver18 checks the full rule, chatter (target ≤ ~0.05)
     and s per gate (report_speed1.md).
  3. **Dives:**
     - New test set results/elements/hgdive.pt: seed 2058, 512 courses, 526 diving gates (hgate2 has 25).
     - New EnvCfg.hg_start_dive: warm starts before the first diving gate. Dives always follow a climb (the start is too low for one), so
       the first horizontal gate is nearly always a climb. Test added.
     - record_hgate_demos.py --dive records the pilot's dive flights into runs/hgate_demos/dive05 (2048 courses, seeds 3200+).
       The pilot passes 72-77 % of dives on hgdive (61 sampled).
     - driver19 then runs hgd1 on the M1 Pro: a dive push from hgc1d with hg_climb 0.2, hg_start_dive 0.8 and dive05 + d05 imitation,
       500 iterations. Then the consolidation hgd1c, 500 iterations. Reports: report_dive.md and dive_rates.md.
- 17:15: **media/hgc1d_500_20261225/ done** (25 files, cp -n to main), and **media/daily_reel/reel_20261226.mp4** (22 clips, cp -n to main).
  - Horizontal-gate successes on courses 113, 412 and 503 (el2c failed each); 47.5 % of the 512 hgate2 courses succeed. No dive clip.
  - Loop-de-loop, multi-loop, hairpin, sliding-gate and movers successes.
- 17:35: Full suite 556 passed (with hg_start_dive).
  - dive05: 1775 of 2048 pilot dive flights kept. mixdive (dive05 + d05) is 3518 flights.
  - Baseline on hgdive (Studio, seeds 11/12): hgc1d 500 passes 4.8 / 5.5 % of diving gates (398 / 400 reached) and 85.2 / 86.6 % of
    climbs; course success 0.2 / 1.4 %.
  - hgd1 started on the M1 Pro at 17:14 (lock held by driver19); 3518 recorded flights loaded.
- 18:15: **hgs1 400 passes the full rule, is 5 % faster than hgc1d and stays smooth** (report_speed1.md, Studio, seeds 11/12):
  - Per gate 0.792 s (hgc1d 0.837, el2c 0.761).
  - old_hard 92.5, gen2 86.7 (hgc1d 94.5 / 87.0).
  - movers 71.9, hard 60.7, mloop 96.4, hairpin 92.2; ldl rate 89.9 (hgc1d 83.3); mgate 88.3.
  - Horizontal-gate climb 83.6 %; everything2 60.9.
  - Roll/pitch chatter (level) 0.032 / 0.034, under the ~0.05 target and sp1e's 0.047 / 0.038.
- **STUDENT TEACHER: elements2 runs/hgs1/ckpt_00400.pt** (full rule, smooth, faster than hgc1d). It replaces hgc1d 500 unless the
  student agent prefers hgc1d's higher old_hard (94.5 vs 92.5).
- hgs2 (M1 Max) is the next speed step from hgs1 400: rewards at about three quarters of el2c, k_smooth kept, 400 iterations.
  driver20 writes report_speed2.md.
- 19:35: **hgs2 400 passes the full rule** (report_speed2.md):
  - Per gate 0.780 s (hgs1 0.792, el2c 0.761: now 2.5 % slower than el2c).
  - old_hard 92.3, gen2 87.0; movers 73.6, hard 62.6, mloop 95.0, hairpin 91.3; ldl rate 91.9; climb 82.6 %.
  - Chatter 0.041 / 0.044 on level courses, 0.052 / 0.038 on everything2: at the ~0.05 limit.
  - It is the speed-line base, but another speed step would break the chatter limit, so the speed line stops here.
  - For students, hgs1 400 (0.032 / 0.034) stays the smoother choice; hgs2 400 if speed matters more.
- 19:40: **Moving-element push** (coordinator; the owner wants more moving obstacles, bobbing blocks and sliding gates; movers ~72-74 %
  is the weakest goal).
  - New test sets:
    - movers_hard (seed 2059): every obstacle moves in plan or bobs; plan 1-2 m/s and 1.5-3.5 m; bobbing 1-2 m/s and 0.8-1.8 m.
    - mgate_hard (seed 2060): 0.7 of eligible gates slide; travel 1.5-3 m; period 1.5-3.5 s; 2330 sliding gates.
  - hgm1 (M1 Max, from hgs1 400, the smoother start), 400 iterations:
    - shares: moving 0.35, bobbing 0.45, sliding 0.4, hairpin 0.18, multi-loop 0.2, old_share 0.45;
    - wider ranges: 90 % of obstacles move, up to 2 m/s and 3.5 m, bobbing to 1.8 m, sliding travel to 3 m, period down to 1.5 s;
    - hgs1's rewards (k_smooth 0.4); d05 imitation 0.02.
  - Then hgm1c (consolidation, old_share 0.6, wider ranges kept, 400 iterations).
  - driver21 checks the full rule, chatter and the hard sets (report_movers.md, movers_rates.md).
- 20:00: **Dive push 1 results (report_dive.md, dive_rates.md, Studio, seeds 11/12).**
  - Dives barely moved: diving gates passed on hgdive 5.1 % (hgc1d 500), then 8.6 % (hgd1 500), then 8.5 % (hgd1c 500).
  - But **hgd1c 500 passes the full rule** and is a strong, smooth teacher:
    - old_hard 93.7, gen2 86.0; movers 73.4; hard 62.8; mloop 97.5; hairpin 94.5; everything2 61.4;
    - climb 87.9 % (hgate2), 92.9 % (hgdive);
    - chatter 0.024 / 0.025; but 0.838 s per gate (calm line, not sped up).
  - Diagnosis (hgate_diag --set hgdive, hgd1c 500, seed 11): 429 dives reached, 32 passed; 312 failures hit the frame, 79 missed.
    - Failed dives arrive at 17.9 m/s 3 m out (feasible ~7.4), 10 deg down at 1.5 m, 45 deg peak nose-down.
    - The passed ones: 17.0 m/s, 16 deg, 63 deg.
    - This is the same pattern as the climbs before hgt7, and dives were still rare in training (they need height, so only after a climb).
  - hgd2 (M1 Pro, from hgd1c 500), 500 iterations:
    - gate heights 3-6.5 m and hg_climb 0, for many more dives;
    - hg_start 0.5 -> 0.2, all before a diving gate;
    - braking k_hg_speed 0.5 above 7 + 1.0 d m/s within 15 m;
    - dive05-only imitation 0.1, 15 % demonstration starts.
  - Then hgd2c (consolidation, 500 iterations). driver22 writes report_dive2.md and dive_rates2.md.
- 22:10: **Moving-element push results (report_movers.md, movers_rates.md, Studio, seeds 11/12).**
  - hgm1c 400 passes the full rule and is the best all-round teacher so far: everything2 64.6, old_hard 93.8, gen2 88.3, ldl rate 92.2,
    hard 63.0, mloop 95.9, hairpin 92.3, mgate 59.1 (rate 89.1), climb 85.3 %, 0.792 s per gate.
  - But movers barely moved: movers 73.7 (hgs1 71.9), movers_hard 60.3 (58.9), mgate_hard 10.5 (11.2).
  - Chatter 0.053 / 0.051 (level) is just over the ~0.05 limit.
  - mgate_hard: each sliding gate is passed only ~57 % (hgs1 and hgm1c alike), and ~320 failures per seed hit the frame.
    Those gates move at up to ~6 m/s, and the actor sees only positions; velocities go to the critic alone.
  - movers_hard failures are mostly cylinder hits (~150 per seed).
  - driver23 (M1 Max):
    - hgm1s: smoothing of hgm1c 400, k_smooth 0.6, 200 iterations.
    - hgm2: actor_motion=1 grafted (zero columns) onto hgm1s 200, sliding gates 0.45 of courses with 0.6 of eligible gates,
      400 iterations.
    - Reports: report_movers2.md and movers_rates2.md.
- 22:25: hgm2 smoke test (256 envs, 2 iterations, from hgm1c 400) OK: actor_motion columns grafted at zero; d05 imitation and demo starts active.
- 22:40: **Dive push 2 failed on dives** (report_dive2.md, dive_rates2.md):
  - Diving gates passed on hgdive: 8.5 % (hgd1c 500), 0.7 % (hgd2 500), 2.5 % (hgd2c 500), despite many more dives, warm starts at the
    dive, strong braking and dive-only imitation.
  - hgd2c 500 still passes the full rule: old_hard 95.0, gen2 86.5, climbs 90.4 % (hgate2) / 96.4 % (hgdive), hairpin 93.7,
    mloop 97.7, movers 71.6, chatter 0.025 / 0.024; slow at 0.863 s per gate.
  - More pushing is not the answer. Suspects: the dive shaping (waypoint above the gate, braking ramp) works against the descent,
    or the dive warm-start states and the pilot's dive flights don't match what the policy meets.
  - Rendering hgd1c dive clips (media/dive_diagnostic_hgd1c_500_20261225/) to look before trying more. The M1 Pro is idle.
- 23:00: **Why dives fail** (media/dive_diagnostic_hgd1c_500_20261225, cp -n to main; frames at the end of the failure clip):
  - The drone reaches the diving gate almost level (~3.6 m), accelerating from 13.8 to 19.2 m/s at up to 98 % throttle.
  - It skims across the flat opening at 18.7 m/s and hits the frame.
  - Cause: the vertical waypoint (hg_wp 1.2 above the gate) is almost at approach height (r 1.5-2.5 above the gate), so progress pulls
    the drone flat and fast towards it. Only then does the target switch to the gate directly below, too late at that speed.
  - hgd3 (M1 Pro, from hgd1c 500) uses hgt6's slanted waypoint (hg_wp 3, angle 35, tol 1: ~2.5 m back and ~1.7 m above the gate on a
    35 deg descent line), otherwise as hgd2. Then hgd3c. driver24 writes report_dive3.md and dive_rates3.md.

## 26 Dec 2026

- 00:05: **driver23 results (report_movers2.md, movers_rates2.md).**
  - hgm1s 200 (k_smooth 0.6): chatter 0.041 / 0.040 (fixed), full rule passed, but it gave back hgm1c's gains: everything2 60.7,
    ldl 89.6, movers 72.0, movers_hard 58.0, mgate_hard 10.0.
  - hgm2 400 (actor motion inputs): chatter 0.040 / 0.036, full rule passed (old_hard 93.3, gen2 87.2, hard 62.3, mloop 95.5,
    hairpin 93.0, 0.778 s per gate); movers 72.9, movers_hard 60.7, mgate 59.5 (rate 89.9), mgate_hard 12.4 (+2).
  - The moving sets have stayed level across hgs1, hgm1c, hgm1s and hgm2 (movers 72-74, movers_hard 58-61, mgate_hard 10-12).
  - hgm3 (M1 Max) continues hgm2 400 for 600 iterations (sliding gates 0.5 of courses) so the actor can learn the new velocity inputs.
    driver25 writes report_movers3.md.
- 00:40: **Feasibility check of the hard moving sets** (coordinator):
  - movers_hard (scripts/movers_feasibility.py, a kinematic clear-window test): each leg is the straight line from the previous gate,
    flown at 8 or 12 m/s from any start time in 0-20 s (waiting allowed), and must stay clear of every moving obstacle (radius 0.17 m).
    - Movers cross 1872 of 3827 legs; only 9 legs (0.24 %, 8 courses, 1.6 %) are blocked at every timing, the same at 8 and 12 m/s.
    - Those 9 behave like static blocks (likely bobbing boxes whose height range always covers the line), and the route goes round them.
    - So **movers_hard is flyable**; policies there (~60 %) are not capped by impossible courses.
  - mgate_hard: new dronerl.pilot.MGateOraclePilot plans HGatePilot's route through each sliding gate where it will be when the plan
    gets there (iterated). scripts/mgate_feasibility.py flies whole courses with it and without timing, at difficulty 0 and 1, and
    bins sliding gates by peak speed and period.
    - 32-course smoke test (difficulty 0): oracle passes 64.9 % of sliding gates vs 77.3 % of still gates; without timing 20.5 %.
    - The 512-course run is going. New test: the oracle's reference crosses a sliding gate's plane where the gate is at that time.
- 00:50: **mgate_hard is flyable** (scripts/mgate_feasibility.py, MGateOraclePilot, 512 courses, Studio):

  | | sliding gates passed (reached) | still gates passed | ratio | course success |
  |---|---|---|---|---|
  | oracle, difficulty 0 | 66.9 % (1009) | 71.2 % (475) | 0.94 | 8.0 % |
  | oracle, difficulty 1 | 60.2 % (864) | 63.3 % (395) | 0.95 | 4.5 % |
  | no timing, difficulty 0 | 28.1 % (622) | 77.2 % (276) | 0.36 | 0.4 % |
  | no timing, difficulty 1 | 24.8 % (560) | 65.6 % (253) | 0.38 | 0.8 % |

  - The oracle's sliding-gate rate is flat across peak speed (0-2 m/s 69.8 %, 2-4 m/s 66.1 %, 4-6 m/s 65.1 %; one gate above 6) and
    period (<2.5 s 67.2 %, 2.5-3.5 s 66.6 %). It nearly matches its own still-gate rate; the rest is the scripted pilot's open-loop
    tracking.
  - So sliding gates there are not infeasible, and the ranges stay as they are; no capped sets are needed. Regular mgate, oracle at
    difficulty 1: 65.6 % sliding vs 64.9 % still.
  - With movers_hard also flyable (0.24 % of legs blocked at every timing), **the hard moving sets measure the policy, not impossible
    courses**. The policies' gap (57 % per sliding gate on mgate_hard, 89 % on mgate) is timing: they fly partly like the no-timing pilot.
  - Implication: the lever that unlocked horizontal gates, imitating a scripted pilot that does the hard part, applies here (imitate
    the oracle). But the flight format (courses.to_arrays / from_arrays) does not store sliding-gate motion (gate_c / gate_mv), and
    demo resets freeze moving obstacles. Format support comes first: store gate_c / gate_mv, restore them with the step counter, test.

## 26 Dec 2026 ~01:00 AEDT: sliding-gate oracle imitation started (coordinator go-ahead)

**Demo-format fix** (dronerl/courses.py, flights.py, env.py):
- Flight course arrays now carry sliding gates and bobbing boxes.
  - `gate_motion (G,5)` = (a_x, a_y, a_z, w, phase), with `gate_pos` holding the centre of a sliding gate.
  - `box_zmotion` (rows as boxes, 3) = (a, w, phase), with the box z holding the centre height.
  - Both are written only when something slides or bobs, so older files and outputs are unchanged.
- `from_arrays` restores `gate_c`/`gate_mv` and `box_cz`/`box_zmv`, with time-0 positions. The flight validator checks the shapes.
- `RaceEnv._demo_reset` no longer freezes moving obstacles. The recorded courses' motion is copied, and `reset_mask`'s `course.advance(steps dt)` puts every obstacle and gate where it was at the sample.
  - Still recorded courses in a moving training state get zero motion (`as_moving`), as before.
  - A moving recording with still training courses raises an error.
  - The Track's `mgates`/`vbox` flags are switched on once if the recordings need them.
  - Note: earlier demo-start runs on moving courses (hgm1–hgm3 with d05) had these obstacles frozen. Reruns of them would now differ.
- Tests (tests/test_demostarts.py):
  - A demo reset on a flight whose gate 3 slides, a cylinder moves and a box bobs: every position matches the sinusoid at steps × 0.01 s, computed in float64, for 8 envs at different times. The new fields also survive save/load.
  - A gen-1 sliding/bobbing course round-trips through to_arrays/from_arrays.
- Full suite: **559 passed**.
- Check on the 26 smoke flights in an hgm4-style env: 64 demo resets, 264 sliding gates, maximum error against the analytic position 0.0. Observations are finite.

**Oracle recorder** `scripts/record_mgate_demos.py`:
- Flies MGateOraclePilot over whole courses with sliding gates on every course (mg_gates 0.6, travel 0.5–3 m, period 1.5–4.5 s, difficulty 0.5, seeds 3300+).
- Keeps flights that passed at least one sliding gate. Crashed flights are cut 0.5 s before the end ("trimmed").
- Smoke test (32 courses, CPU): 26 kept, 42 of 57 sliding gates passed.
- Recording `runs/mgate_demos/o05` started 00:58 on the M1 Pro (2048 courses, under the M1 Pro lock, which is released at the end).

**hgm4 / hgm4c** (runs/hgm4/cmd.sh, runs/hgm4c/cmd.sh), hgc1 recipe:
- hgm4: 400 iterations from the base.
  - Oracle imitation 0.05 → 0 by 400, plus 10% demonstration starts.
  - mg_share 0.6 (travel 0.5–3, period 1.5–4), bobbing 0.35, moving 0.25, old_share 0.5.
  - hgm3's rewards: k_smooth 0.6, actor_motion 1, lr 1.5e-4.
- hgm4c: 300 iterations of consolidation from hgm4 400. Imitation 0.02 → 0, 5% demonstration starts, mg_share 0.5, old_share 0.6, lr 1e-4 decaying from 100.
- Base: `runs/el/pick_hgm4_base.py`.
  - Candidates: hgm3 600, hgm3 400, hgm2 400.
  - Eligible if old_hard ≥ 85.9 and gen2 ≥ 82.5 (two-seed means) and chatter ≤ 0.05.
  - Then the highest mgate_hard + movers_hard wins; hgm2 400 is the fallback.
- `runs/el/driver26.sh` (PID 32324):
  - waits for the demos and for driver25;
  - picks the base;
  - runs hgm4 and then hgm4c on the M1 Max (free after hgm3);
  - evaluates on the Studio (full sets at hgm4 400 and hgm4c 200/300, plus chatter);
  - writes report_mgate4.md and mgate_rates4.md, then ALL_DONE_26.
- Gate: the full rule plus chatter ≤ ~0.05. Target metrics: mgate_hard (hgm2 400: 12.4) and movers_hard (60.7).

## 26 Dec 2026 ~01:50 AEDT: dive results (driver24); M1 Pro to an online dive expert (coordinator: M1 Pro is mine to schedule)

**driver24 (report_dive3.md, dive_rates3.md, Studio, seeds 11/12): the hgd3 line did not raise dives.**
- Diving gates passed on hgdive:
  - hgd3 300/500: 3.5 / 3.4 %;
  - hgd3c 300/400/500: 4.0 / 2.6 / 1.8 %;
  - for comparison, hgd1c 500: 8.5 %.
- hgd3 itself fails the base rule (old_hard 79.1, gen2 63.9).
- hgd3c 500 passes the full rule: old_hard 94.6, gen2 85.5, climbs 94.0 %, chatter 0.025/0.024. But it dives worse than hgd1c.
- Conclusion: three runs imitating the pilot's recorded dive flights (hgd1–hgd3, two shapings) all failed. The slanted waypoint did not help.

**Diagnosis that points to the lever** (scripts/dive_expert_check.py, hgd1c 500, hgdive, 256 envs, difficulty 0.5, MPS):
- From slow warm starts (8–15 m before the dive at 6–10 m/s), the policy alone passes 31.6 % of dives.
- On whole courses it passes 19 of 172 dive gates (11 %): the failures come from its own fast, flat approach.
- Handing control to the new online expert 20 m before the dive raises this to **106 of 172 (61.6 %)**. So expert labels on the policy's *own* states are achievable.
- The recorded flights never show those states, which explains why offline imitation did not transfer.
- The expert flying the warm starts alone: 58.2 %.

**pilot.DiveExpert** (new; train.py `--bc-dive-expert`), a DAgger-style online expert for PPO's BC term:
- Within 20 m of a diving horizontal gate, HGatePilot plans (segment mode) from the drone's current position and speed.
- It replans when the drone strays more than 1 m (at most every 20 steps).
- It follows the plan by the nearest point ahead (lead 3 samples), not by the clock.
- Weight 1 while the plan is active and the dive gate or the gate after it is next; 0 elsewhere.
- Pilot.__call__ now takes its reference index from `_index()`, which is unchanged for the existing pilots.
- New test (tests/test_hgate_pilot.py): no plan and weight 0 on a course without horizontal gates; nearest-point tracking on a hand-made plan (index 20 + lead 3).
- Full suite: **560 passed**.
- Smoke test: 256 envs, 3 iterations, the online term is active (bc 0.03–0.08).

**hgd4 / hgd4c** (runs/hgd4/cmd.sh, runs/hgd4c/cmd.sh), M1 Pro via runs/el/driver28.sh (PID 35917):
- hgd4: from hgd1c 500, 500 iterations.
  - Online dive expert 0.5 → 0. The online loss is averaged over all samples, and only dive approaches carry weight.
  - hgd1c shaping (hg_wp 1.2) plus braking (k_hg_speed 0.5 above 7 m/s within 15 m).
  - hg_start 0.4 → 0.15, all before dives; dive05 demo starts 0.1 (states only).
  - old_share 0.3, hg_share 0.6, hg_climb 0.2.
- Started 01:25; runs at 5.2 s per iteration (planning overhead small).
- hgd4c: consolidation, 400 iterations, old_share 0.65, expert 0.1 → 0 by 300.
- driver28 evaluates hgd4 300/500 and hgd4c 200/400 (full sets at 500/400) plus chatter, then writes report_dive4.md and dive_rates4.md (ALL_DONE_28).
- Gate: the full rule plus chatter.

**hgm4b** (second hgm4 arm, twice the imitation and demo starts, runs/hgm4b/cmd.sh, driver27):
- Stopped before launch: the dive lever was ready, and dives get the M1 Pro first. Marked with runs/hgm4b/done; it can be queued later.
- Oracle recording o05 finished on the M1 Pro (see driver26.log for the summary).

## 26 Dec 2026 ~01:55 AEDT: hgm3 results (driver25: report_movers3.md, movers_rates3.md, Studio, seeds 11/12)

- **hgm3 600 passes the full rule** and is the new movers base.
  - old_hard 91.5, gen2 85.4, everything2 61.8, hard 61.4, mloop 96.7, hairpin 90.7, ldl 89.3 %, 0.768 s per gate.
  - Moving sets: movers 72.2, movers_hard 60.7, mgate 58.1, **mgate_hard 15.4** (hgm2 400: 12.4).
  - Chatter 0.046 / 0.043 (level, seed 11), within the 0.05 limit.
- hgm3 400 has chatter 0.051 / 0.045, over the limit.
- The longer continuation gave about +3 on mgate_hard; the other moving sets stayed flat.
- Oracle demos o05: 1381 of 2048 flights kept; 2410 of 3541 sliding gates passed (68 %).
- driver26 picked **hgm3 600** as the hgm4 base (pick_hgm4_base.py: eligible, highest mgate_hard + movers_hard).
  - hgm4 started 01:43 on the M1 Max: 4.1 s per iteration, behaviour cloning on 611k oracle samples, demo starts 10 %.
  - ETA: hgm4 400 at ~02:15, then hgm4c (300) at ~02:40, then evaluations.

## 26 Dec 2026 ~04:10 AEDT: online dive expert results (driver28: report_dive4.md, dive_rates4.md, Studio, seeds 11/12)

- **Dives: the online expert did not raise them either.**
  - Diving gates passed on hgdive: hgd4 300/500 2.5 / 2.2 %; hgd4c 200/400 6.3 / 6.2 %. hgd1c 500 had 8.5 %.
  - hgd4 also lost climbs (78.1 %) and gen2 (82.4, fails the rule).
  - The online BC term stayed small (bc ~0.04): weight 0.5 averaged over all samples, of which few are dive approaches. RL's own gradient dominated.
  - The hand-over test showed the labels are achievable, so the next step would be a much stronger or normalised online weight (or a share of episodes flown by the expert, DAgger beta). It is not queued: dives have absorbed four runs without gain, and the next try needs a decision.
- **hgd4c 400 is nonetheless the best all-round teacher so far and passes the full rule.**

  | old_hard / gen2 | everything2 | ldl | hard / mloop / hairpin | movers | chatter | s/gate | climbs (hgdive) |
  |---|---|---|---|---|---|---|---|
  | 95.3 / 87.7 | 66.0 | 75.3 % | 66.5 / 99.2 / 90.6 | 73.4 | 0.024 / 0.022 | 0.844 | 93.9 % |

- STUDENT TEACHER: runs/hgd4c/ckpt_00400.pt. It passes the full rule, is smooth, and has the best everything2/hard so far; it does not dive (6.2 %); 0.844 s per gate (hgs1 400: 0.792).
- **hgm4 line (driver26, still evaluating hgm4c 300): oracle imitation works on sliding gates.**
  - mgate_hard: 15.4 (hgm3 600) → 16.7 / 18.8 (hgm4 200/400) → 20.6 / 22.9 / **24.6** (hgm4c 100/200/300).
  - mgate: 58.1 → 64.8.
  - movers 73.8 and movers_hard 59.6, flat.
  - hgm4c 200: old_hard 90.0/90.1, gen2 86.4/85.1. hgate2 dipped (49.1 → 44.5 at hgm4c 200, back to 48.7 at 300).
- Laptops (both busy):
  - M1 Pro: hgm4b (second arm, twice the imitation and demo starts) from hgm3 600, then hgm4bc. driver27 (PID 53432) was re-pointed to hgm3 600 and launched at 04:06.
  - M1 Max: hgm5 (continuation of hgm4c 300, imitation 0.03, mg_share 0.6, 400 iterations). driver29 (PID 53586), started 04:07.

## 26 Dec 2026 ~04:30 AEDT: dives parked; moving-obstacle oracle tried; "one teacher" consolidations queued (coordinator)

- **Dives parked** (the owner deprioritised them; four runs without gain). No dive runs are queued.
- **Moving-obstacle oracle** (pilot.MoverOraclePilot, scripts/movers_oracle_eval.py, results/elements/movers_oracle.jsonl; movers_hard, 128 courses, difficulty 0, Studio):
  - The oracle plans the HGatePilot route at speed caps 14–5.5 m/s and start delays 0–2 s, and flies the fastest plan that stays 0.45 m clear of every moving obstacle at the time it is there.
  - Course success: 21.1 % (no timing: 8.6 %). For 65 of 128 courses no plan is clear.
  - A per-leg time warp (each leg slowed by the first clear factor 1–0.35, greedy) does worse: 14.1 %, with 79 courses unclear.
  - The policies already reach ~60 % (hgm3 600: 60.7). Timing alone cannot teach movers_hard: the obstacles sweep up to 3.5 m across the route, so a useful oracle must also dodge sideways (a space-time planner).
  - Not recorded, not trained. Kept as a tool.
- **One teacher good at everything** (both arms queued automatically):
  - hgu2 (runs/hgu2/cmd.sh) → hgu2c, M1 Max after hgm5's training (driver30, PID 54405).
    - From hgd4c 400 (the all-rounder) with the sliding-gate recipe: actor_motion grafted, oracle imitation 0.05 → 0, 10 % demo starts.
    - hgd4c's mix with mloop 0.2, hairpin 0.15, pl3 0.35, ldl 0.2, hg 0.3, sliding gates 0.45, movers 0.2; hgd4c's rewards with k_smooth 0.5. 400 + 300 iterations.
  - hgu1 (runs/hgu1/cmd.sh), M1 Pro after hgm4b/hgm4bc (driver31, PID 54980).
    - Consolidates the first hgm teacher that passes the full rule with chatter ≤ 0.05 (pick_hgu1_base.py: hgm5 400, else hgm4c 300, else hgm4c 200) with hgd4c's mix, sliding gates 0.35, light imitation 0.01; 400 iterations.
  - Both evaluate every set (movers, mgate, hgate2, everything2, ldl, hard, mloop, hairpin, hgdive) plus chatter.
  - The owner's list (sliding gates and moving blocks, multiple power loops, hairpins, loop-de-loops, random horizontal gates) is covered by these mixes.

## 26 Dec 2026 ~04:35 AEDT: hgm4 line results (driver26: report_mgate4.md, mgate_rates4.md, Studio, seeds 11/12)

- **hgm4c 300 passes the full rule, chatter 0.043 / 0.041 (level, seed 11).**

  | old_hard / gen2 | everything2 | ldl | hard / mloop / hairpin | movers / movers_hard | mgate / mgate_hard | sliding gates passed (mgate) | s/gate |
  |---|---|---|---|---|---|---|---|
  | 92.1 / 86.8 | 63.9 | 76.9 % | 62.8 / 97.5 / 88.3 | 73.8 / 59.6 | 64.8 / **24.6** | 92.2 % | 0.770 |

- Oracle imitation took mgate_hard 15.4 → 24.6 and mgate 58.1 → 64.8 at the same chatter. hgate2 is level (49.1 → 48.7). movers_hard is flat.
- STUDENT TEACHER: runs/hgm4c/ckpt_00300.pt, the best on sliding gates and the fastest passing teacher (0.770 s per gate). It passes the full rule with chatter 0.043. For an all-rounder without sliding gates see hgd4c 400 (0.844 s per gate); hgu1/hgu2 aim to combine the two.
- driver31 picked hgm4c 300 as the hgu1 base. hgu1 runs on the M1 Pro after hgm4bc.

## 26 Dec 2026 ~06:50 AEDT: hgm4b / hgm5 results (driver27, driver29; report_mgate4b.md, report_mgate5.md, Studio, seeds 11/12)

- **hgm5 400 (continuation of hgm4c 300) passes the full rule and is the best sliding-gate teacher.**

  | old_hard / gen2 | everything2 | ldl | hgate2 | hard / mloop / hairpin | movers / movers_hard | mgate / mgate_hard | s/gate |
  |---|---|---|---|---|---|---|---|
  | 93.4 / 87.4 | 63.5 | 75.3 % | 51.8 | 63.3 / 95.2 / 92.2 | 73.6 / **61.0** | 63.6 / **26.6** | 0.770 |

  - Chatter 0.049 / 0.038, just inside the limit.
  - STUDENT TEACHER: runs/hgm5/ckpt_00400.pt. It passes the full rule, mgate_hard 26.6, 0.770 s per gate; chatter 0.049, at the limit (hgm5s smooths it).
- **hgm4b (second arm, twice the imitation (0.1) and twice the demo starts (0.2)) was worse.**
  - It forgot (gen2 78–80, failing the rule until hgm4bc 300 passed at 89.5 / 82.8).
  - mgate_hard 18.5 (hgm4b 400) and 20.1 (hgm4bc 300), against hgm4c's 24.6.
  - Lesson: oracle imitation at 0.05 helps; at 0.1 with 20 % demo starts it costs more than it brings.
- hgu1 (from hgm4c 300) and hgu2 (from hgd4c 400) have finished training; they are being evaluated (driver30/31).
- Laptops:
  - M1 Pro: **hgm6** (driver32, PID 77695), from hgm5 400. Imitation of the oracle and the horizontal-gate pilot flights (runs/mgate_demos/mixhg = o05 + d05 links, 3124 flights) at 0.03, hg_share 0.35, to lift hgate2 (the weakest set), 400 iterations.
  - M1 Max: **hgm5s** after hgu2c (driver33, PID 77999). Smoothing of hgm5 400: k_smooth 0.8, imitation 0.02, 200 iterations.

## 26 Dec 2026 ~07:15 AEDT: smoothness for students (coordinator: aim for chatter ~0.025); hgu1 / hgu2 first results

- Student line: s3p (teacher hgd4c 400, chatter 0.024) is the best student; s3q (teacher hgm4c 300, chatter 0.043) regressed. Teachers for students should aim at ~0.025, not just ≤ 0.05.
- Chatter (level, seed 11, roll / pitch), measured directly:
  - hgu1 400: 0.050 / 0.041, too choppy.
  - **hgu2 400: 0.026 / 0.025; hgu2c 200: 0.023 / 0.024.**
- Evaluations so far (driver30/31 still running; Studio, seeds 11/12):
  - **hgu2c 200** (from hgd4c, calm rewards, oracle imitation):
    - old_hard 96.3, gen2 88.9, everything2 65.4, movers 72.2, **movers_hard 63.9**, mgate 66.0, hgate2 54.5, ldl 75.6 %;
    - but mgate_hard 15.3.
    - hgu2c 300 so far: movers 73.7, **movers_hard 65.7** (the best yet), mgate 66.6.
  - hgu1 400 (from hgm4c 300): old_hard 91.0, gen2 85.1, mgate_hard 22.1, movers_hard 57.6. Choppy and below hgm5 on most sets.
- Replacements and additions:
  - **hgm5s stopped** at ~iteration 60, before any checkpoint (runs/hgm5s/STOPPED). It kept hgm5's fast rewards, which would not reach ~0.025.
  - It is replaced by **hgm5c** (runs/hgm5c/cmd.sh, M1 Max, driver34, PID 79715): from hgm5 400 with hgd4c's calm speed terms and k_smooth 0.9, oracle imitation 0.02, 300 iterations.
  - **hgu3** (runs/hgu3/cmd.sh, M1 Pro after hgm6, driver35, PID 80236): continues hgu2c 300 (smooth) with the same calm rewards, k_smooth 0.5, sliding gates on 0.6 of courses (period 1.5–3.5 s), oracle imitation 0.04 → 0 by 500, 10 % demo starts, 600 iterations.
    - Goal: raise mgate_hard towards hgm5's 26.6 at chatter ~0.025.
  - hgm6 (M1 Pro) keeps the fast hgm rewards. It tests whether d05 imitation lifts hgate2; it is not a student teacher unless smoothed.

## 26 Dec 2026 07:44 AEDT: hgu2c teacher for students (posted automatically by runs/el/post_hgu2c.sh)

- STUDENT TEACHER: runs/hgu2c/ckpt_00300.pt
- Passes the full rule (runs/el/report_hgu2.md); chatter 0.0235 (level, roll/pitch max). Smooth all-rounder from hgd4c 400 with sliding-gate imitation; mgate_hard is its weak set (~15).
- 07:50: hgu1 final (report_hgu1.md): 200 and 400 pass the base rule (old_hard 91.9/91.0, gen2 85.3/85.1), but chatter is 0.054 / 0.050, mgate_hard 21–22 and everything2 59–60, below hgm5 400 and far below hgu2c 300. Consolidating the fast hgm teacher with hgd4c's mix did not make it smooth. The hgu1 line ends here; arm A (hgu2 → hgu2c → hgu3, calm rewards) is the one-teacher line.

## 26 Dec 2026 ~09:35 AEDT: hgm5c, hgu3, hgm6 results (driver32/34/35; Studio, seeds 11/12; chatter = level, seed 11, roll / pitch)

| checkpoint | old_hard / gen2 | everything2 | hgate2 | movers_hard | mgate / mgate_hard | chatter | full rule |
|---|---|---|---|---|---|---|---|
| hgu2c 300 (student teacher) | 97.0 / 90.7 | 68.7 | 61.9 | 65.7 | 67.4 / 17.0 | 0.023 / 0.023 | yes |
| hgm5 400 | 93.4 / 87.4 | 63.5 | 51.8 | 61.0 | 63.6 / 26.6 | 0.049 / 0.038 | yes |
| **hgm5c 300** | 91.8 / 85.0 | 60.7 | 48.9 | 57.4 | 62.6 / **23.5** | **0.029 / 0.027** | yes |
| hgu3 600 | 94.9 / 86.5 | 62.6 | 52.0 | 59.4 | 65.6 / 20.6 | 0.028 / 0.025 | yes |
| hgm6 400 | 90.6 / 84.7 | 60.6 | 52.7 | 60.2 | 61.8 / 22.6 | 0.041 / – | yes |

- **hgm5c 300** (hgm5 with calm speed terms, k_smooth 0.9) is the smooth sliding-gate teacher: chatter 0.029, keeping 23.5 of hgm5's 26.6 on mgate_hard. It lost generality (everything2 60.7, movers_hard 57.4).
- **hgu3** (hgu2c pushed on sliding gates, 600 iterations): mgate_hard rose only 17 → 20.6, while everything2 (68.7 → 62.6) and movers_hard (65.7 → 59.4) fell. It is worse than hgu2c overall; the line ends.
- **hgm6** (d05 + oracle imitation for horizontal gates): hgate2 52.7 against 51.8, no gain; mgate_hard fell to 22.6. Closed.
- Next: two arms from hgm5c 300 with hgu2c's course mix and calm rewards, 300 iterations (driver36, PID 96496), started 09:32.
  - hgm5d: k_smooth 0.7, M1 Max.
  - hgm5e: k_smooth 1.0, M1 Pro.
  - Target: chatter ~0.025, mgate_hard > 20, everything2 back towards 65+.

## 26 Dec 2026 ~11:55 AEDT: hgm5d / hgm5e (driver36, report_hgm5de.md; Studio, seeds 11/12)

| checkpoint | old_hard / gen2 | everything2 | hgate2 | movers_hard | mgate / mgate_hard | hard / mloop / hairpin | chatter | full rule |
|---|---|---|---|---|---|---|---|---|
| **hgm5d 300** (k_smooth 0.7) | 94.3 / 85.9 | 62.7 | 52.5 | 58.0 | 63.9 / **25.9** | 62.4 / 99.6 / 93.1 | 0.030 / 0.027 | yes |
| hgm5e 300 (k_smooth 1.0) | 88.1 / 79.8 | 54.6 | 42.3 | 50.8 | 57.5 / 21.6 | 51.6 / 97.3 / 90.3 | 0.029 / 0.026 | no (gen2) |

- hgm5d 300 is the best smooth sliding-gate teacher: better than hgm5c 300 on every set, with mgate_hard nearly back to hgm5's 26.6.
- k_smooth 1.0 was not smoother and forgot the ordinary courses.
- The hgm lineage levels off at ~0.028 chatter; the hgd4c lineage (hgu2c) is at 0.023.
- No STUDENT TEACHER line was posted for hgm5d (0.030 is above the ~0.025 target, and the student queue acts on that text). The coordinator decides; hgm5d 300 is the sliding-gate option.
- Next (driver37), from hgm5d 300, 300 iterations:
  - hgm5f: k_smooth 0.7, old 0.65, M1 Max;
  - hgm5g: k_smooth 0.5, old 0.7, M1 Pro.
- 12:00, coordinator: no STUDENT TEACHER line for hgm5d. The student agent uses hgm5d 300 directly as one arm of its next pair. Report hgm5f / hgm5g if one reaches everything2 ≥ ~66 with mgate_hard ≥ 24 and chatter ≤ 0.028.

## 26 Dec 2026 ~14:15 AEDT: hgm5f / hgm5g (driver37, report_hgm5fe.md; Studio, seeds 11/12)

| checkpoint | old_hard / gen2 | everything2 | hgate2 | movers_hard | mgate / mgate_hard | hard / mloop / hairpin | chatter | full rule |
|---|---|---|---|---|---|---|---|---|
| **hgm5f 300** (k_smooth 0.7, old 0.65) | 95.1 / 86.8 | 63.4 | 53.8 | 60.7 | 67.7 / **28.1** | 64.4 / 99.4 / 92.9 | 0.028 / 0.027 | yes |
| hgm5g 300 (k_smooth 0.5, old 0.7) | 95.2 / 86.7 | 62.9 | 53.8 | 59.6 | 67.7 / 26.8 | 64.2 / 99.4 / 91.6 | 0.029 / 0.028 | yes |

- hgm5f 300 has the best mgate_hard yet (28.1) at chatter 0.028.
- It misses the coordinator's everything2 ≥ ~66 (63.4, still rising: 61.2 → 63.4). More ordinary courses (hgm5g) did not help.
- Next (driver38, PID 21522), from hgm5f 300, 300 iterations:
  - hgm5h: final std 0.08, M1 Max;
  - hgm5i: final std 0.06, M1 Pro.

## 26 Dec 2026 ~16:30 AEDT: hgm5h / hgm5i (driver38, report_hgm5he.md; Studio, seeds 11/12)

| checkpoint | old_hard / gen2 | everything2 | hgate2 | movers_hard | mgate / mgate_hard | chatter | full rule |
|---|---|---|---|---|---|---|---|
| hgm5h 300 (std 0.08) | 95.5 / 87.1 | 63.4 | 55.9 | 60.4 | 67.3 / 27.3 | 0.031 / 0.025 | yes |
| hgm5i 300 (std 0.06) | 93.3 / 83.3 | 61.3 | 48.4 | 54.9 | 63.1 / 25.3 | 0.029 / 0.028 | yes |

- Neither meets the coordinator's target (everything2 ≥ ~66, mgate_hard ≥ 24, chatter ≤ 0.028).
- The hgm line has levelled off at everything2 ~63: each continuation dips at iteration 200 and returns to the same level by 300. A lower final std hurts.
- hgm5f 300 remains the best of the line (mgate_hard 28.1, chatter 0.028 / 0.027, everything2 63.4).
- Two different approaches (driver39, PID 25760), both started 16:29:
  - **hgu4**, M1 Max: a gentle continuation of hgu2c 300 with hgu2c's own recipe (sliding gates 0.4, imitation 0.02, 400 iterations). It comes at the target from the everything2 side; hgu3's hard push had cost everything2.
  - **hgm5j**, M1 Pro: hgm5h 300 with more of everything2's static elements (ldl 0.3, horizontal gates 0.4, hairpin 0.2, mloop 0.25), 300 iterations.

### 26 Dec 2026 18:45 AEDT: hgu4 / hgm5j results (driver39); hgm5k and hgu5 started (driver40)

Studio, seeds 11/12. Target from main: everything2 >= ~66, mgate_hard >= 24, chatter <= 0.028.

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin | chatter (roll / pitch) | full rule |
|---|---|---|---|---|---|---|---|---|
| hgu4 200 | 66.7 | 17.3 | 65.4 | 57.0 | 96.3 / 89.4 | - | 0.026 / 0.022 | yes |
| hgu4 400 | 67.9 | 16.8 | 64.1 | 59.4 | 96.7 / 89.3 | 68.3 / 99.4 / 93.9 | 0.023 / 0.021 | yes |
| hgm5j 200 | 59.4 | 26.6 | - | - | - | - | 0.030 | - |
| hgm5j 300 | 64.7 | 28.4 | 60.1 | 55.5 | 95.2 / 87.2 | 64.3 / 99.5 / 93.0 | 0.029 / 0.026 | yes |

- Neither meets the target. hgu4 is smooth and general, but mgate_hard has stayed at ~17 all along the hgu line.
  hgm5j has the best mgate_hard so far (28.4), and everything2 is still rising (59.4 -> 64.7 from iteration 200 to 300), but roll chatter is 0.029.
- Next (driver40):
  - **hgm5k**, M1 Max: continue hgm5j 300 with the same recipe (k_smooth 0.7, lr decay from 100, std -> 0.08), 300 iterations, seed 247.
    The aim is to keep everything2 rising while the decay brings chatter down.
  - **hgu5**, M1 Pro, under the lock: hgu4 400 with hgm4-strength oracle imitation (demo starts 0.1, bc 0.05 over 400 iterations),
    keeping hgu4's mix and calm rewards, 400 iterations, seed 248. It tests whether imitation alone lifts mgate_hard on the smooth line.
- driver40 evaluates hgm5k 200/300 and hgu5 200/400, measures chatter, and writes runs/el/report_hgm5k_hgu5.md.

### 26 Dec 2026 21:05 AEDT: hgm5k / hgu5 results (driver40); hgm5l and hgm5m started (driver41)

Studio, seeds 11/12 (mean). The chatter set is `level`, seed 11, roll / pitch.

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin (report) | chatter | full rule |
|---|---|---|---|---|---|---|---|---|
| hgm5k 200 | 62.0 | 27.2 | 59.1 | 51.9 | 94.8 / 85.5 | 63.5 / 99.5 / 94.6 | 0.030 / 0.027 | yes |
| hgm5k 300 | 65.1 | **29.8** | 59.5 | 57.1 | 95.8 / 87.7 | 65.6 / 99.7 / 93.5 | 0.0285 / 0.0254 | yes |
| hgu5 200 | 60.4 | 17.9 | 57.0 | 45.3 | 95.2 / 84.3 | 59.2 / 98.5 / 94.5 | 0.027 / 0.025 | yes |
| hgu5 400 | 66.4 | 17.8 | 61.8 | 58.9 | 96.2 / 89.0 | 67.4 / 98.4 / 95.5 | 0.027 / 0.024 | yes |

- **hgm5k 300 is very close to the target:** mgate_hard 29.8 (≥ 24), everything2 65.1 (target ~66), roll chatter 0.0285 (limit 0.028).
  everything2 is still rising across the line: 63.4 (hgm5h), 64.7 (hgm5j), 65.1 (hgm5k).
- **hgu5:** imitation at hgm4 strength did not move mgate_hard on the smooth hgu line (17.8). The hgu line is closed for sliding gates.
- Next (driver41), both from hgm5k 300, 300 iterations:
  - **hgm5l**, M1 Max, seed 249: k_smooth 0.8, lr 7e-5, std -> 0.07 (aimed at chatter);
  - **hgm5m**, M1 Pro under the lock, seed 250: the identical recipe (aimed at everything2).

### 26 Dec 2026 23:20 AEDT: hgm5l / hgm5m results (driver41); hgm5n and hgm5o started (driver42)

Studio, seeds 11/12 (mean). Chatter on the `level` set, seed 11, roll / pitch.

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin | chatter | full rule |
|---|---|---|---|---|---|---|---|---|
| hgm5l 200 | 62.5 | 28.5 | 58.1 | 53.9 | 94.8 / 86.1 | 63.4 / 99.6 / 94.9 | 0.028 / 0.025 | yes |
| hgm5l 300 | 64.9 | **30.0** | 61.3 | 58.2 | 96.0 / 87.3 | 65.9 / 99.5 / 94.9 | **0.026 / 0.025** | yes |
| hgm5m 200 | 63.8 | 27.4 | 61.2 | 53.4 | 95.5 / 87.0 | 63.7 / 99.4 / 92.9 | 0.030 / 0.023 | yes |
| hgm5m 300 | 63.1 | 30.8 | 59.2 | 57.0 | 95.4 / 86.2 | 64.4 / 99.5 / 95.3 | 0.031 / 0.025 | yes |

- **hgm5l 300 meets mgate_hard (30.0) and chatter (0.026); everything2 is 64.9, about 1 short of ~66.** The extra smoothing worked without
  costing mgate_hard. hgm5m, the plain continuation, got choppier (0.031) and did not gain everything2.
  everything2 on this line is levelling off near 65: hgm5k 65.1, hgm5l 64.9, hgm5m 63.1.
- Next (driver42), both from hgm5l 300 with hgm5l's smoothing (k_smooth 0.8), 300 iterations, aimed at everything2:
  - **hgm5n**, M1 Max, seed 251: ldl 0.35, hgate 0.45, sliding-gate courses 0.35 (was 0.45), lr 5e-5;
  - **hgm5o**, M1 Pro under the lock, seed 252: old 0.55 (was 0.65), i.e. more element courses, lr 7e-5.
- 26 Dec ~23:30: main says the M1 Max goes to the new safety-knob agent (worktree `safety`) once hgm5n finishes. driver42 starts no further
  runs, so nothing to change. From now on only the M1 Pro is used for this line.

### 27 Dec 2026 01:40 AEDT: hgm5n 300 MEETS THE TARGET (driver42); hgm5p started (driver43, M1 Pro only)

Studio, seeds 11/12 (mean). Chatter on the `level` set, roll / pitch.

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin | chatter | full rule |
|---|---|---|---|---|---|---|---|---|
| hgm5n 200 | 64.4 | 28.4 | 59.6 | 54.5 | 94.4 / 86.9 | 65.8 / 99.5 / 94.8 | 0.027 / 0.027 | yes |
| **hgm5n 300** | **66.7** | **31.4** | 63.0 | 60.7 | 95.7 / 88.6 | 67.9 / 99.4 / 96.3 | **0.027 / 0.024** (s11 and s12) | yes |
| hgm5o 200 | 61.9 | 29.2 | 59.2 | 51.4 | 94.4 / 86.4 | 63.8 / 99.6 / 94.1 | 0.025 / 0.026 | yes |
| hgm5o 300 | 64.5 | 29.0 | 59.7 | 55.7 | 95.3 / 87.2 | 65.9 / 99.9 / 95.4 | 0.024 / 0.024 | yes |

- **hgm5n 300 (`runs/hgm5n/ckpt_00300.pt`) meets main's target:** everything2 66.7 (≥ ~66), mgate_hard 31.4 (≥ 24), chatter 0.027 (≤ 0.028)
  on both seeds. It is the best sliding-gate teacher so far and is also the best on hgate2 / hairpin.
  Recipe: fewer sliding-gate courses (0.35), more ldl/hgate. Reported to main; no STUDENT TEACHER line posted (main decides).
- hgm5o (old 0.55) was smoother but did not lift everything2.
- The M1 Max is idle and now belongs to the safety agent.
- **hgm5p**, M1 Pro under the lock: polish of hgm5n 300, same recipe, lr 4e-5, 300 iterations, seed 253 (driver43).

### 27 Dec 2026 03:05 AEDT: hgm5p results (driver43); hgm5q started (driver44, M1 Pro)

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin | chatter (s11) | full rule |
|---|---|---|---|---|---|---|---|---|
| hgm5p 200 | 63.8 | 28.2 | 59.1 | 53.9 | 94.6 / 85.8 | 64.3 / 99.3 / 96.1 | 0.027 / 0.028 | yes |
| hgm5p 300 | **67.9** | 30.1 | 63.1 | 60.2 | 95.4 / 88.1 | 68.2 / 99.8 / 95.3 | 0.0286 / 0.027 | yes |

- hgm5p 300 has the best everything2 so far (67.9) but roll chatter 0.0286 is just over 0.028, so **hgm5n 300 stays the pick**.
- **hgm5q**, M1 Pro: hgm5p 300 with k_smooth 0.9 (hgm5e at 1.0 had failed gen2), lr 4e-5, 300 iterations, seed 254.

### 27 Dec 2026 04:20 AEDT: hgm5q results (driver44); the hgm5 line has stopped improving; M1 Pro idle

| | everything2 | mgate_hard | movers_hard | hgate2 | old_hard / gen2 | hard / mloop / hairpin | chatter (s11) | full rule |
|---|---|---|---|---|---|---|---|---|
| hgm5q 200 | 61.1 | 26.5 | 58.5 | 55.0 | 93.6 / 84.6 | 61.5 / 99.3 / 95.1 | 0.029 / 0.028 | yes |
| hgm5q 300 | 62.7 | 28.1 | 60.2 | 56.6 | 94.7 / 85.8 | 63.9 / 99.7 / 95.6 | 0.028 / 0.026 | yes |

- k_smooth 0.9 made everything worse than hgm5p 300 / hgm5n 300 and barely lowered chatter.
- Continuations past hgm5n swap everything2 against chatter around the same point (hgm5p: 67.9 / 0.0286; hgm5q: 62.7 / 0.028).
- **hgm5n 300 stays the line's result.** The M1 Pro is left idle (lock released) pending main's direction; no further hgm5 arms.

### 26 Dec 2026 ~23:55 AEDT: safety knob (worktree `safety`, branch `safety` from elements-perf2 52c82a1)

Owner's request: a number between 0 and 1 for the deployed drone, 0 = no safety (speed over everything), 1 = safest, without training a
whole new drone. A DAgger student can only show the knob if its labels vary with it, so: a knob-conditioned teacher (fine-tuned), then
the student continues from its base with the knob as an extra input. Both grafts are zero-initialised.

- **Env** (`EnvCfg.safety`, default off = bit-identical): per-episode s, drawn from its own generator (`safety_ends` 0.2 of episodes at
  exactly 0 or 1, the rest uniform; `safety_fixed` >= 0 pins it for evaluation/deployment), constant through the flight, appended as the
  LAST column of the actor observation and of the critic input (after raw_from, never normalised; no existing column moves).
- **Reward** per env, multiplier m(s) = lo^(1-2s) for s <= 0.5, hi^(2s-1) above (exactly 1 at s = 0.5, so s = 0.5 is the old reward
  bit for bit; tested): crash/miss 0.5 -> 2, time cost 2.5 -> 0.7, smoothness and body rate 0.7 -> 2, near-miss cost 0.3 -> 2.5 with
  its distance 0.5 -> 1 x near_clear (not above 1: a centred gate pass has 0.59 m clearance and near_clear 0.6 already sits there).
  Success rule, the 0.5 s stop, gate and finish bonuses unchanged, so s = 0 still has to finish.
- **Graft:** pre-knob teachers load through the existing `ppo.graft_wider_inputs` (zero column in actor.0 / critic.0, norm stats
  extended): bit-identical actions and values at every s (test, and safety_sweep --graft on hgd4c 400 gives identical numbers at s = 0 and 1).
- **Student** (branch `safety-student` = student-el + the two commits, for the student agent to cherry-pick; also on `safety`):
  MemStudent/CountStudent(knob=True), knob last in the vector input, `graft_knob` (zero column in vec.0.weight, bit-identical incl. heads
  and unroll), `distill.py --knob` (teacher must be knob-aware; labels at the same per-episode s; --init from a pre-knob student grafts).
- **Eval:** `scripts/safety_sweep.py CKPT --s 0 0.25 0.5 0.75 1 --sets old_hard gen2 everything2 level --seeds 11 12 [--graft]`:
  success, crash reasons, s/gate, chatter (roll/pitch |da| as action_smoothness.py), mean throttle, time with throttle > 0.9, speeds.
- Tests: tests/test_safety.py (10: hand-computed reward differences for every scaled term, bit-identity at s = 0.5 and with the knob off,
  draw distribution, masked resets, independent random streams, graft at any s, train.py resume graft, policy override);
  tests/test_safety_student.py (4, on safety-student).
- **sf1a** queued on the M1 Max (`~/drone-ai-remote/safety`, git archive of safety c116ecc, venv linked to elements2's): `runs/sf1a/cmd.sh`,
  from hgd4c 400 (runs/teachers/hgd4c_00400.pt, copied from student-el), hgd4c's course mix and rewards + safety=1, no online dive
  expert (it would label every s the same), critic warm-up 20, lr 1e-4 decaying from 200, std 0.12 -> 0.08, 4096 envs, bank 16384,
  500 iterations, ckpt every 100, seed 301. `runs/sf1a/launch.sh` there waits for hgm5n (PID 71637) to exit, then starts.
  Pass rule (main): at s = 1 within ~2 points of hgd4c 400 on old_hard / gen2 / element sets, chatter <= ~0.026; at s = 0 clearly faster
  (s/gate, throttle); monotonic in between.
- Smoke run on the Studio (256 envs, 25 iterations, niced): graft message as expected, critic warm-up then actor updates, no errors.
- 26 Dec ~23:55: full suite on safety 570 passed (Studio CPU, 10 min). sf1a started on the M1 Max at ~23:50 (after hgm5n), ~3.3 s/iteration
  at 4096 envs: training ends ~00:35, ckpts every 100. `runs/sf1a/after.sh` there then sweeps (results to runs/sf1a/sweep.jsonl there,
  copied back to runs/sf1a/remote/ here by `runs/sf1a/sync.sh`, a Studio background loop every 10 min): hgd4c 400 (no knob) and sf1a 500 at
  s = 0, 0.25, 0.5, 0.75, 1 on old_hard / gen2 (1000 random courses) / everything2 / level, seeds 11 and 12; then the hard set, seed 11;
  then sf1a 300 / 400 at s = 0 and 1.
- Student commits: they live on branch `safety-student` (student-el df0fda2 + 973119c teacher/env knob + 978c6c6 student knob; both apply
  cleanly to student-el; student-el's full suite + the new tests run there). They do NOT go onto `safety`: elements-perf2's student.py /
  distill.py are far behind student-el's (no grow, action_refinement, sel-elem, loop weight), so the cherry-pick conflicts and resolving
  it would mean importing student-el's whole student stack into the teacher branch. Aborted; the student agent should take the two
  commits from safety-student.
- `scripts/safety_media.py`: side-by-side clips (s = 0 left, s = 1 right, same courses and disturbances), tested on the smoke checkpoint.

### 27 Dec 2026 00:00-00:35 AEDT: sf1a learns the knob too slowly; sf1b (scaled knob column) and sf1c (+ dense end terms) on the M1 Max

- sf1a early checks (Studio, seed 11, 256 courses of everything2 + 256 level flights, s = 0 vs 1; runs/sf1a/early_studio.jsonl):
  | ckpt | everything2 succ s0 / s1 | throttle s0 / s1 | > 0.9 s0 / s1 | level s/gate s0 / s1 | actor knob weights mean abs |
  |---|---|---|---|---|---|
  | 100 | 62.5 / 61.7 | 0.413 / 0.408 | 0.504 / 0.501 | 0.679 / 0.679 | 0.005 (other inputs 0.26) |
  | 200 | 66.0 / 62.9 | 0.465 / 0.456 | 0.546 / 0.540 | (same) | 0.012 |
  The critic picked the knob up (0.17), the actor hardly. Two reasons: (1) Adam moves each weight by ~lr per step, so a raw [0, 1]
  column changes behaviour slowly; (2) the multipliers barely separate the ends: most of a crash's cost is the gate and finish reward it
  loses (the same at every s), and the discount (0.998 per step) already sets the time preference.
- Fixes (commits on safety, also on safety-student): `EnvCfg.safety_obs` k: the observed column is k (2s - 1) (centred, larger; graft
  still exact); dense end terms `sf_fast` (+ k max(0, 1 - 2s) progress min(v, 30) / 20 per step, not after the last gate) and `sf_slow`
  (- k max(0, 2s - 1) max(0, v - sf_vsafe) per step). Both 0 at s = 0.5, so s = 0.5 stays exactly the plain reward (tests by hand).
  Student input on safety-student: `knob_feature(s)` = 4 (2s - 1) for the same reason.
- **sf1b** (M1 Max, started 00:09, PID 72169): as sf1a with safety_obs 4, lr_max 1.5e-4 decaying from 300, 600 iterations, seed 302.
- **sf1a stopped** at iteration 270 (00:18; runs/sf1a/STOPPED there; checkpoints 100/200 kept, copied to runs/sf1a/remote/).
- **sf1c** (M1 Max, started 00:18, PID 72380): as sf1b plus sf_fast 0.5, sf_slow 0.01 above 16 m/s, seed 303, 600 iterations.
- Both at 4096 envs on one GPU (~7 s per iteration each): ETA ~01:45. `runs/sf1c/after.sh` there waits for both, then sweeps hgd4c 400 / sf1c 600 / sf1b 600 at
  s = 0 ... 1 (old_hard, gen2, everything2, level; seeds 11, 12), the hard set, and 400 / 500 at s = 0, 1 -> runs/sf1c/sweep.jsonl,
  copied back by runs/sf1c/sync.sh.
- 27 Dec ~00:30: **sf1b ckpt 100 already responds to the knob** (Studio, seed 11, same quick check as sf1a): level (256 flights) s = 0 / 1:
  throttle 0.280 / 0.178, > 0.9 41.2 / 36.9 %, s/gate 0.713 / 0.755, success 97.3 / 97.7; everything2 (256): throttle 0.402 / 0.329,
  s/gate 0.834 / 0.855, success 66.0 / 66.0, crash 33.6 / 32.4. Actor knob weights 0.011 (x4 column). The scaled column works.
- 27 Dec ~00:55: **sf1c ckpt 100** (same check): level s = 0 / 1: s/gate 0.696 / 0.759, throttle 0.329 / 0.157, > 0.9 43.4 / 35.4 %,
  roll chatter 0.022 / 0.021, success 99.6 / 99.6; everything2: s/gate 0.826 / 0.883, throttle 0.451 / 0.283, success 66.8 / 67.2, crash
  32.8 / 32.0. Stronger split than sf1b at the same point (0.834 / 0.855). The sweep was cut down to stages (runs/sf1c/after.sh there):
  (a) hgd4c, sf1c 600, sf1b 600 at s = 0, 0.5, 1 on old_hard / everything2 / level, seeds 11 + 12, 512 each; (b) s = 0.25, 0.75; (c) gen2
  and hard at s = 0, 1 (seed 11); (d) 400 / 500 at s = 0, 1.
- 27 Dec ~01:25: **sf1c ckpt 300** (Studio, seed 11, 256 each), s = 0 / 0.5 / 1: level s/gate 0.702 / 0.735 / 0.782, throttle 0.333 /
  0.225 / 0.102, > 0.9 44.5 / 37.6 / 29.8 %, roll chatter 0.0219 / 0.0203 / 0.0187, success 99.6 / 100 / 100; everything2 s/gate 0.822 /
  0.855 / 0.899, throttle 0.484 / 0.350 / 0.203, success 67.2 / 69.9 / 63.3. Speed, throttle and chatter are monotonic in s; success on
  everything2 is not (s = 1 lower, within ~2 sigma at 256). To check in the full sweep: whether slow flying loses courses with moving
  obstacles or the 12+ gate ones (timeouts / moving hits).
- 27 Dec ~01:45: **teacher-agnostic rerun prepared** (coordinator: hgm5n 300 from elements2 meets the full target; hgd4c stays the main
  arm while the student's next teacher is decided). Nothing in the knob code depends on the teacher: `train.py --resume` grafts any
  pre-knob checkpoint (zero column, norm stats extended), and the reward terms live in `EnvCfg`. Checked on hgm5n 300 (with its
  actor_motion inputs): grafted at s = 0 and s = 1 and ungrafted give identical flights (32 level flights, CPU). `runs/sf2n/cmd.sh` =
  hgm5n's course mix and rewards + sf1c's knob settings, lr 1e-4 from 300, warm-up 20, 600 iterations, no mgate BC demos (one speed for
  every s). Copied to the M1 Max with runs/teachers/hgm5n_00300.pt; not launched (the M1 Max is running the sf1b / sf1c sweep). If sf1c's
  settings change after the sweep, carry them over to sf2n.

### 27 Dec 2026 ~02:40 AEDT: **sf1c 600 passes: the safety-knob teacher** (sweep on the M1 Max, results/safety/sweep_m1max.jsonl)

Sweep (`scripts/safety_sweep.py`, M1 Max, seeds 11 + 12 x 512 where two seeds are shown, else seed 11 x 512; hgd4c 400 flown without the
knob; tables: `scripts/safety_table.py results/safety/sweep_m1max.jsonl`). sf1c 600, success % / s per gate:

| set | hgd4c 400 | s = 0 | s = 0.25 | s = 0.5 | s = 0.75 | s = 1 |
|---|---|---|---|---|---|---|
| old_hard (2 seeds) | 94.8 / 0.861 | 93.7 / 0.824 | 95.1 / 0.838 | 95.8 / 0.854 | 96.2 / 0.874 | 95.8 / 0.895 |
| everything2 (2 seeds) | 65.4 / 0.841 | 66.7 / 0.809 | 68.0 / 0.823 | 68.3 / 0.836 | 71.0 / 0.855 | 69.0 / 0.870 |
| level (2 seeds) | 99.6 / 0.699 | 99.3 / 0.673 | 99.6 / 0.686 | 99.8 / 0.702 | 99.9 / 0.718 | 99.8 / 0.734 |
| gen2 | 88.1 / 0.886 | 85.5 / 0.845 | | | | 90.6 / 0.912 |
| hard | 64.1 / 0.805 | 64.1 / 0.781 | | | | 69.7 / 0.827 |
| hairpin | 70.1 / 0.858 | 71.7 / 0.826 | | | | 75.8 / 0.892 |
| mloop | 83.0 / 0.769 | 82.2 / 0.744 | | | | 81.8 / 0.789 |
| ldl | 74.6 / 0.692 | 76.0 / 0.670 | | | | 77.5 / 0.716 |
| hgate | 17.0 / 1.044 | 12.7 / 0.995 | | | | 20.5 / 1.083 |
| movers | 72.9 / 0.908 | 76.8 / 0.865 | | | | 76.8 / 0.939 |

Level set (the chatter set) s = 0 -> 1: throttle 0.430 / 0.379 / 0.321 / 0.264 / 0.216 (hgd4c 0.347), throttle > 0.9 47.4 / 44.0 / 39.8 /
35.7 / 32.9 % (43.6), mean speed 18.7 -> 17.3 m/s (18.2), chatter roll 0.0299 / 0.0281 / 0.0261 / 0.0244 / 0.0231, pitch 0.0248 -> 0.0227
(hgd4c 0.0244 / 0.0217).

- **Pass:** at s = 1 every set is within 2 points of hgd4c or above it (mloop -1.2, others +0.2 to +5.7), chatter 0.023 / 0.023 (limit
  ~0.026). At s = 0 it is clearly faster: s per gate 3-5 % below hgd4c and 7-9 % below s = 1 on every set, more throttle (0.43-0.68
  vs 0.13-0.49), and it crashes a little more (old_hard 6.3 vs 4.2 %, gen2 14.5 vs 9.4 %, hgate 77.7 vs 67.8 %). s per gate, throttle,
  share > 0.9, speed and chatter are monotonic in s on every set; success rises with s up to 0.75 and is flat (within noise) to 1.
- Note: s = 1 here means "slower, smoother, wider margins"; it does not make hard sets easy (hgate 20.5 %). Crash reasons barely change
  with s (HIT_CYLINDER / HIT_GATE / HIT_BOX dominate at every s).
- sf1b 600 (scaled knob only, no end terms) also responds but the spread is about half: level s per gate 0.685 -> 0.711, throttle 0.391 ->
  0.304. sf1c is the knob teacher. ckpt 400 / 500 of both are worse than 600 (everything2 seed 11: sf1c 400 59-61 %, 500 62-65 %).
- Teacher: runs/teachers/sf1c_00600.pt (md5 6d37564d..., also in safety-student/runs/teachers/). Not copied to checkpoints/ (needs the
  owner's OK).
- Media: media/safety_knob_sf1c_20261227/ (4 side-by-side clips, s = 0 left / s = 1 right, everything2 courses, seed 11; README.md has the
  laps), copied with cp -n to the main repo's media/.
- **Student, prepared (not launched; the student agent decides):** cherry-pick onto student-el, in order: 973119c 978c6c6 4235fac bad4e05
  72d0007 ca52bd5 (branch safety-student). Checked on a scratch tree at student-el dbed71a: applies cleanly, test_safety /
  test_safety_student / test_student 47 passed, and a 2-iteration smoke distill with sf1c 600 and s4b last600 runs (knob grafted, teacher
  overrides safety + safety_obs 4). Copy runs/teachers/sf1c_00600.pt into student-el, then (s4i's flags with --knob and the knob teacher):
  `.venv/bin/python -u scripts/distill.py --name NEXT_SF --arch count --init runs/start/s4b_last600.pt --knob --teacher runs/teachers/sf1c_00600.pt --long --long-share 1 --window --near 10 4 --leds --numbers --replan 20 --max-gates 28 --track gen=1 old_share=0.5 pl3_room=1 split_room=1 mloop_room=1 hp_room=1 ldl_room=1 gates_hi=12 old_max_gates=15 gap_share=0.25 leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0 pl3_share=0.12 split_share=0.15 split_pl3=1 split_tries=8 dive_share=0 density_mix=0.05,0.15,0.3,0.5 mloop_share=0.05 hp_share=0.06 hp_tries=6 long_share=0.15 ldl_share=0.08 hg_share=0.04 vmove_share=0.15 mg_share=0.15 move_share=0.1 level_share=0.15 pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.15 level_share=0.4 --set bank_steps=14400 route_replan_cap=0.5 mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20 --envs 512 --horizon 100 --chunks 8 --epochs 1 --iters 600 --lr 5e-5 --warm 0 --eval-every 100 --eval-episodes 256 --save-every 100 --fov 90 110 --tilt 42 48 --cam-noise 2 1 --own-from 0.8 --own-to 0.8 --inject 0.05 --sel-extra --sel-elem 256 --compile --phys latency_walk=0.004 latency_jitter=0.002 tw_range=4,8 --max-rss-gb 40`
- hgm5n variant: runs/sf2n/cmd.sh (sf1c's settings, hgm5n's mix), ready on the M1 Max, not launched. The M1 Max is idle.

### 27 Dec 2026 02:45 AEDT: sf2n launched on the M1 Max (coordinator's request)

- sf2n = runs/sf2n/cmd.sh: the sf1c knob fine-tune from hgm5n 300 (elements2) with hgm5n's own course mix and rewards, lr 1e-4 from 300,
  critic warm-up 20, 600 iterations, seed 311, 4096 envs, no mgate BC demos. Started 02:45 (PID 74260); graft message checked in the log.
  ETA ~03:45 (alone on the GPU, ~5 s per iteration incl. evals).
- `runs/sf2n/after.sh` there (PID 74284) waits for it, then sweeps hgm5n 300 (no knob) vs sf2n 600 -> runs/sf2n/sweep.jsonl: (a) s = 0 /
  0.5 / 1 on old_hard, everything2, level (chatter), seeds 11 + 12 x 512; (b) mgate_hard (whole set) s = 0 / 1, seeds 11 + 12; (c) s =
  0.25 / 0.75; (d) gen2, hard, hairpin, mloop, ldl, hgate, movers at s = 0 / 1, seed 11 x 512; (e) 400 / 500 at s = 0 / 1. ETA ~05:15.
- results/elements/mgate_hard.pt copied from elements2 (md5 ee638b8a...) to this worktree and the M1 Max. Studio watcher runs/sf2n/sync.sh.
- 27 Dec ~03:20: **sf2n ckpt 300 responds weakly** (Studio, seed 11, 256 each; hgm5n 300 alongside). Level s = 0 / 1: s/gate 0.629 / 0.638
  (hgm5n 0.628), throttle 0.677 / 0.628 (0.639), chatter pitch 0.0287 / 0.0279 (hgm5n 0.0240); everything2 62.5 / 64.8 % (hgm5n 68.8),
  s/gate 0.787 / 0.801 (0.802). sf1c at the same point: level 0.702 / 0.782. Differences from sf1c: lr 1e-4 (sf1c 1.5e-4), and a teacher
  that is already faster (mean speed 20 m/s vs 18) with hgm5n's k_smooth 0.8. Waiting for 600 and the sweep before deciding on a rerun
  with sf1c's lr.
- 27 Dec ~03:50: **sf2n 600 quick check** (Studio, seed 11, 256): level s = 0 / 1 s/gate 0.635 / 0.655 (hgm5n 0.628), throttle 0.624 / 0.523
  (0.639), chatter 0.0299 / 0.0275 roll, 0.0260 / 0.0246 pitch (hgm5n 0.0274 / 0.0240); everything2 69.9 / 68.8 % (68.8), s/gate 0.792 /
  0.821 (0.802). It holds hgm5n's success and responds in the right direction, but the spread is ~3 % on level (sf1c ~9 %), and s = 0 is
  not faster than hgm5n. Full sweep (runs/sf2n/after.sh) running on the M1 Max since 03:45, ETA ~05:15.
- **sf2o queued** behind that sweep (runs/sf2o/queue.sh, M1 Max; `touch runs/sf2o/STOPPED` there to skip): sf2n with a stronger knob,
  lr 1.5e-4 (sf1c's), sf_fast 1.0, sf_slow 0.02; 600 iterations (~50 min) then its own sweep. ETA results ~07:30.

### 27 Dec 2026 ~04:20 AEDT: sf2n sweep: **sf2n 600 does not pass** (results/safety/sweep_sf2n_m1max.jsonl, M1 Max)

sf2n 600 vs hgm5n 300 (no knob), success % / s per gate (2 seeds x 512 for the first four rows; mgate_hard whole set x 2 seeds; else seed 11 x 512):

| set | hgm5n 300 | s = 0 | s = 0.25 | s = 0.5 | s = 0.75 | s = 1 |
|---|---|---|---|---|---|---|
| old_hard | 96.3 / 0.818 | 96.1 / 0.800 | 96.1 / 0.809 | 95.7 / 0.819 | 95.5 / 0.830 | 94.9 / 0.843 |
| everything2 | 67.9 / 0.811 | 68.3 / 0.797 | 68.4 / 0.804 | 69.2 / 0.809 | 68.4 / 0.817 | 67.6 / 0.827 |
| level | 99.3 / 0.632 | 99.4 / 0.639 | 99.1 / 0.643 | 99.5 / 0.648 | 99.6 / 0.654 | 99.7 / 0.660 |
| mgate_hard | 31.4 / 0.875 | 29.6 / 0.856 | | | | 27.5 / 0.902 |
| gen2 | 87.3 / 0.836 | 86.1 / 0.825 | | | | 86.7 / 0.861 |
| hard | 65.6 / 0.778 | 64.6 / 0.764 | | | | 62.9 / 0.791 |
| hairpin | 74.0 / 0.820 | 72.1 / 0.807 | | | | 74.4 / 0.842 |
| mloop | 82.8 / 0.744 | 81.8 / 0.730 | | | | 81.2 / 0.757 |
| ldl | 78.5 / 0.664 | 78.7 / 0.651 | | | | 77.1 / 0.677 |
| hgate | 18.9 / 1.008 | 18.4 / 0.990 | | | | 17.2 / 1.035 |
| movers | 74.2 / 0.858 | 72.9 / 0.840 | | | | 73.2 / 0.887 |

Level (chatter set) s = 0 -> 1: chatter roll 0.0297 -> 0.0274, pitch 0.0258 -> 0.0246 (hgm5n 0.0269 / 0.0241); throttle 0.639 -> 0.535 (0.648).

- Monotonic in s (s per gate, throttle, chatter on every set), but the spread is small: s per gate +3-6 % from s = 0 to 1 (sf1c 7-9 %), and
  s = 0 is barely faster than hgm5n (level slower: 0.639 vs 0.632). Success does not rise with s: at s = 1 mgate_hard is -3.9 (fails the
  2-point rule), hard -2.7, the rest within 2. Chatter at s = 1 0.0274 / 0.0246 is hgm5n's own level (0.0269 / 0.0241), above 0.026 roll.
- ckpt 400 / 500 are no better (everything2 seed 11 62.9-67.4 %).
- Next: sf2o (lr 1.5e-4, sf_fast 1.0, sf_slow 0.02) started 04:17 on the M1 Max by runs/sf2o/queue.sh (PID 75396), training to ~05:10,
  then its own sweep (same sets incl. mgate_hard) -> runs/sf2o/sweep.jsonl, ETA ~06:00; Studio watcher runs/sf2o/sync.sh copies it to
  runs/sf2o/remote/. sf1c (from hgd4c) remains the knob teacher.

### 27 Dec 2026 04:30 AEDT: safety branch merged; sf3a / sf3b (knob fine-tunes from sf1c 600) on the M1 Pro (driver45)

- Main's direction: students taught by hgm-line teachers keep regressing (s4i with hgm5n too). The student moves to the safety-knob teacher
  sf1c 600 (safety worktree). This line now improves that lineage. No more hgm arms.
- `git merge safety` into elements-perf2 (1a1f0e6). LOG.md conflicted only because both branches had appended entries; I kept both.
  Full suite: 572 passed. runs/teachers/sf1c_00600.pt copied from the safety worktree (md5 6d37564d).
- **Studio baseline:** sf1c 600 swept at s = 0 and 1, seeds 11/12, on old_hard, gen2, everything2, level, hgate, hgate2, ldl, movers,
  movers_hard, mloop, hairpin and hard, into results/safety/sweep_sf3_studio.jsonl. The candidates are swept with the same command on the same machine.
- **sf3a** (runs/sf3a/cmd.sh, M1 Pro under the lock, 2048 envs, ~3.9 s per iteration):
  - starts from sf1c 600 with sf1c's rewards and knob settings (safety=1, safety_obs=4, sf_fast 0.5, sf_slow 0.01, k_smooth 0.4);
  - shares raised moderately: ldl 0.2 -> 0.3, hgate 0.25 -> 0.35, vmove 0.2 -> 0.3, move 0.1 -> 0.15, mloop 0.15 -> 0.22; sliding gates 0.2 -> 0.1;
  - lr 5e-5 decaying from 150, 400 iterations, checkpoints every 100, seed 321.
- **sf3b** follows on the M1 Pro: stronger shares (ldl 0.35, hgate 0.45, vmove 0.35, move 0.2, mloop 0.3, sliding gates 0.05), seed 322.
- driver45 sweeps ckpt 300 and 400 of each on the Studio.
- Pass rule (main's):
  - at s = 1, within 2 points of sf1c 600 on old_hard, gen2, everything2 and the element sets, with chatter ≤ 0.026;
  - s = 0 still clearly faster;
  - real gains on hgate, ldl, movers and mloop.

### 27 Dec 2026 06:30 AEDT: sf3a sweep (Studio): no real gains; sf3c queued behind sf3b (driver46)

Success %, s = 0 / s = 1, seeds 11/12 (Studio, results/safety/sweep_sf3_studio.jsonl; table from runs/sf3/pivot.py):

| set | sf1c 600 | sf3a 300 | sf3a 400 |
|---|---|---|---|
| old_hard | 94.8 / 96.5 | 95.1 / 96.0 | 94.6 / 96.4 |
| gen2 | 87.6 / 89.6 | 87.2 / 90.0 | 86.9 / 89.6 |
| everything2 | 65.0 / 68.2 | 65.0 / 68.4 | 63.2 / 67.0 |
| hgate | 14.2 / 20.3 | 16.5 / 19.2 | 14.0 / 18.8 |
| hgate2 | 55.7 / 60.1 | 57.2 / 58.4 | 59.4 / 56.2 |
| ldl | 76.3 / 79.1 | 75.9 / 79.5 | 73.3 / 76.5 |
| movers | 74.8 / 76.4 | 73.2 / 74.3 | 73.0 / 74.1 |
| movers_hard | 60.0 / 64.5 | 60.4 / 66.8 | 61.7 / 63.4 |
| mloop | 82.0 / 82.7 | 80.7 / 83.1 | 79.6 / 83.3 |
| hairpin | 71.9 / 74.8 | 72.4 / 76.3 | 70.2 / 75.9 |
| hard | 66.3 / 67.8 | 66.6 / 69.2 | 65.6 / 67.7 |
| chatter at s = 1 (level, roll / pitch) | 0.023 / 0.023 | 0.019 / 0.022 | 0.020 / 0.022 |
| s per gate (level, s = 0 / 1) | 0.673 / 0.734 | 0.704 / 0.776 | 0.686 / 0.752 |

- **sf3a does not pass.**
  - At s = 1 it is mostly within 2 points (sf3a 300: movers -2.1, hgate2 -1.7) and smoother, but none of the targeted sets gains:
    hgate, ldl, movers and mloop are all flat or down.
  - Its s = 0 is slower than sf1c's (level 0.704 vs 0.673 s per gate).
  - Raising shares at lr 5e-5 for 400 iterations does not move these sets.
  - hgate is mostly the diving gates (the dive line is parked), so it is unlikely to move without a dive fix.
- sf3b 300 so far: similar (everything2 64.4 / 69.0, hgate 16.5 / 18.5).
- **sf3c** (runs/sf3c/cmd.sh, driver46): sf3a's shares at sf1c's own lr 1.5e-4 decaying from 300, 600 iterations, seed 323. It waits for the
  M1 Pro lock, so it starts when sf3b finishes. Sweeps of ckpt 500 / 600 follow.

### 27 Dec 2026 07:20 AEDT: **sf3b 400 passes** (Studio sweep); sf3c looks worse; sf3d queued (driver47)

Success %, s = 0 / s = 1, seeds 11/12 (Studio):

| set | sf1c 600 | sf3b 300 | **sf3b 400** | change at s = 1 |
|---|---|---|---|---|
| old_hard | 94.8 / 96.5 | 94.8 / 96.2 | 96.0 / 97.0 | +0.5 |
| gen2 | 87.6 / 89.6 | 87.3 / 90.1 | 89.1 / 90.8 | +1.2 |
| everything2 | 65.0 / 68.2 | 64.4 / 69.0 | 67.7 / 69.5 | +1.3 |
| hgate | 14.2 / 20.3 | 16.5 / 18.5 | 18.8 / 20.5 | +0.2 (s = 0: +4.6) |
| hgate2 | 55.7 / 60.1 | 57.9 / 58.9 | 61.7 / 61.7 | +1.6 (s = 0: +6.0) |
| ldl | 76.3 / 79.1 | 77.5 / 79.6 | 80.2 / 82.3 | **+3.2** |
| movers | 74.8 / 76.4 | 73.4 / 75.5 | 74.6 / 76.9 | +0.5 |
| movers_hard | 60.0 / 64.5 | 61.4 / 63.7 | 63.9 / 65.2 | +0.7 (s = 0: +3.9) |
| mloop | 82.0 / 82.7 | 81.7 / 82.5 | 83.7 / 84.8 | **+2.1** |
| hairpin | 71.9 / 74.8 | 71.8 / 76.4 | 74.6 / 78.2 | **+3.4** |
| hard | 66.3 / 67.8 | 64.7 / 67.8 | 68.1 / 70.0 | +2.2 |
| level chatter at s = 1 (roll / pitch) | 0.023 / 0.023 | 0.022 / 0.023 | 0.021 / 0.021 | |
| s per gate s = 0 / s = 1 (level; everything2) | 0.673 / 0.734; 0.809 / 0.868 | | 0.692 / 0.761; 0.816 / 0.877 | |

- **sf3b 400 (runs/sf3b/ckpt_00400.pt, copied to runs/teachers/sf3b_00400.pt, md5 e5b6fbc1) passes main's rule:**
  - at s = 1, every set is at or above sf1c 600, with chatter 0.021 (limit 0.026);
  - s = 0 is still clearly faster than s = 1 (8-10 % fewer s per gate on level and everything2), but about 1-3 % slower than sf1c's s = 0;
  - real gains at s = 1 on ldl +3.2, hairpin +3.4 and mloop +2.1, and at s = 0 on hgate, hgate2 and movers_hard;
  - movers is flat (+0.5), and hgate at s = 1 is flat (the dives).
- sf3c 500 (lr 1.5e-4) is worse on seed 11 so far (everything2 59.3 / 62.9, old_hard 93.8 / 95.3). Its sweep continues.
- **sf3d** (driver47, waiting on the lock after sf3c): continues sf3b 400 with the same shares, lr 5e-5 decaying from 100, 300 iterations,
  seed 324, sweeps at 200 / 300. sf3b was still improving from 300 to 400.

### 27 Dec 2026 09:40 AEDT: sf3c / sf3d sweeps (Studio); sf3b 400 stays the pick; M1 Pro idle

Success %, s = 0 / s = 1, seeds 11/12:

| set | sf1c 600 | sf3b 400 | sf3c 600 | sf3d 200 | sf3d 300 |
|---|---|---|---|---|---|
| old_hard | 94.8 / 96.5 | 96.0 / 97.0 | 95.4 / 96.6 | 96.0 / 96.5 | 96.0 / 96.9 |
| gen2 | 87.6 / 89.6 | 89.1 / 90.8 | 87.5 / 88.8 | 90.5 / 89.5 | 90.3 / 91.1 |
| everything2 | 65.0 / 68.2 | 67.7 / 69.5 | 63.5 / 66.9 | 67.9 / 67.7 | 68.4 / 69.4 |
| hgate | 14.2 / 20.3 | 18.8 / 20.5 | 16.9 / 19.5 | 18.5 / 20.3 | 16.9 / 22.1 |
| hgate2 | 55.7 / 60.1 | 61.7 / 61.7 | 58.2 / 58.2 | 59.4 / 58.9 | 61.2 / 64.0 |
| ldl | 76.3 / 79.1 | 80.2 / 82.3 | 77.0 / 80.6 | 81.3 / 82.6 | 81.8 / 82.6 |
| movers | 74.8 / 76.4 | 74.6 / 76.9 | 71.0 / 74.6 | 75.8 / 77.1 | 76.4 / 76.1 |
| movers_hard | 60.0 / 64.5 | 63.9 / 65.2 | 60.8 / 63.0 | 63.1 / 63.9 | 62.0 / 62.9 |
| mloop | 82.0 / 82.7 | 83.7 / 84.8 | 80.9 / 82.6 | 84.0 / 82.7 | 84.3 / 83.9 |
| hairpin | 71.9 / 74.8 | 74.6 / 78.2 | 72.7 / 75.5 | 74.8 / 77.4 | 74.5 / 78.4 |
| hard | 66.3 / 67.8 | 68.1 / 70.0 | 63.9 / 68.6 | 69.5 / 68.6 | 69.9 / 70.6 |
| chatter s = 1 (roll / pitch) | 0.023 / 0.023 | 0.021 / 0.021 | 0.021 / 0.020 | 0.019 / 0.021 | 0.020 / 0.021 |
| level s per gate s = 0 / s = 1 | 0.673 / 0.734 | 0.692 / 0.761 | 0.700 / 0.777 | 0.698 / 0.774 | 0.693 / 0.761 |

- **sf3c** (lr 1.5e-4) fails: it is worse than sf1c on most sets at both s, and its s = 0 is slower.
- **sf3d 300** is about equal to sf3b 400: hgate +1.6 and hgate2 +2.3 at s = 1, against movers_hard -2.3 vs sf3b (62.9, which is 1.6 under
  sf1c's 64.5, so still inside the 2-point rule); the rest is within ±1. No clear gain over sf3b 400.
- **sf3b 400 stays this line's teacher** (runs/teachers/sf3b_00400.pt). The M1 Pro is idle pending main's direction.

### 27 Dec 2026 ~05:40 AEDT: sf2o sweep: **stronger knob, but does not pass either** (results/safety/sweep_sf2o_m1max.jsonl, M1 Max)

sf2o 600 (from hgm5n 300; lr 1.5e-4, sf_fast 1.0, sf_slow 0.02), success % / s per gate, hgm5n 300 in brackets:
old_hard s = 0 / 0.5 / 1: 95.1 / 95.0 / 95.8 (96.3), s/gate 0.794 / 0.824 / 0.866 (0.818); everything2 63.6 / 67.7 / 65.3 (67.9), 0.790 /
0.815 / 0.842 (0.811); level 98.2 / 98.6 / 99.3 (99.3), 0.629 / 0.650 / 0.681 (0.632), chatter roll 0.0277 / 0.0248 / 0.0236, pitch 0.0258 /
0.0239 / 0.0229 (0.0269 / 0.0241). s = 0 / 1 (seed 11 x 512; mgate_hard 2 seeds): mgate_hard 27.4 / 28.3 (31.4), gen2 83.0 / 86.1 (87.3),
hard 65.2 / 63.3 (65.6), hairpin 68.6 / 72.1 (74.0), mloop 79.7 / 80.5 (82.8), ldl 76.2 / 75.4 (78.5), hgate 17.8 / 19.1 (18.9), movers
71.5 / 71.5 (74.2).

- The spread is now like sf1c's (level s/gate +8 % from s = 0 to 1, throttle 0.683 -> 0.433) and chatter at s = 1 passes (0.0236 /
  0.0229). But success is 2-4 points below hgm5n on most sets at every s (s = 1: mgate_hard -3.1, ldl -3.1, movers -2.7, everything2
  -2.5, hard -2.3), so it fails the 2-point rule. s = 0 loses more (everything2 -4.3, hairpin -5.5, gen2 -4.3).
- Reading: hgm5n's fine element skills (sliding gates especially) are fragile under a 600-iteration fine-tune at lr 1.5e-4 without its
  mgate BC demos; sf1c did not have this problem from hgd4c. Options if the student moves to hgm5n: (1) sf2o settings plus hgm5n's mgate
  demo BC term (it labels one speed, but only on demo starts, 5 %); (2) a low-lr consolidation of sf2o (lr 5e-5, 300 iterations, like
  hgm5n's own last step). Not launched; the M1 Max is idle. sf1c remains the knob teacher.

### 27 Dec 2026 05:50 AEDT: sf4a, sliding gates in the sf1c (hgd4c) lineage (coordinator; hgm lineage is out for students)

- **Code** (tests 574 passed, 2 new in test_safety.py):
  - `ppo.graft_wider_inputs(..., keep_last=True)`: new input columns go in front of the last one. train.py uses it when the resumed
    checkpoint already has the knob, so the knob stays last when inputs are added (here actor_motion). Test: knob checkpoint with a
    nonzero knob weight, grafted onto actor_motion, identical actions at every s; appending after the knob instead changes them.
  - Bug fixed: recorded flights for behaviour cloning got a raw 0.5 in the knob column; with the scaled column (safety_obs 4) the
    neutral value is 0. Now `env.safety_feature(s, cfg)` (also used by observe) at `--bc-knob` (default 0.5). No earlier run used BC
    with the knob, so no result is affected.
- **sf4a** (runs/sf4a/cmd.sh, M1 Max, PID 75888, started 05:50, ETA ~06:45 + sweep ~07:45): from sf1c 600, knob and rewards unchanged;
  sliding gates on 0.4 of courses with hgm's ranges (mg_gates 0.6, travel 0.5-3 m, period 1.5-4 s); actor_motion grafted at zero;
  timing-oracle imitation runs/mgate_demos/o05 (elements2; 1382 flights, 611k samples, linked on the M1 Max to elements2's copy)
  weight 0.04 -> 0 by iteration 400 of 600, 10 % demo starts. Knob vs one-speed demos: the demos are all sliding-gate courses, so
  imitation only touches those states; it is labelled at the neutral knob (s = 0.5, column 0) and ends 200 iterations before the end,
  leaving the knob-conditioned reward alone at the finish. lr 1e-4 decaying from 200, std 0.10 -> 0.08, critic warm-up 10. Smoke run
  (Studio, 128 envs, 2 iterations): graft (actor + obs_norm only; critic unchanged), BC and demo starts all work.
- Prior evidence: elements2's hgu2/hgu2c/hgu3 tried the same recipe from hgd4c 400 (actor_motion, o05 imitation 0.04-0.05, sliding
  gates 0.45-0.6) and reached mgate_hard 15-17 (hgu2c) and 20.6 (hgu3 600, losing everything2 68.7 -> 62.6). The hgm line got to 24-28
  with faster rewards. The pass mark 24 is therefore not assured.
- Sweep (runs/sf4a/after.sh there): sf1c 600 and sf4a 600 at s = 0 / 0.5 / 1 on mgate_hard and mgate (2 seeds); sf4a on old_hard /
  everything2 / level (2 seeds x 512), gen2 / hard / element sets at s = 0 / 1 (seed 11), s = 0.25 / 0.75; 400 / 500 on mgate_hard and
  everything2. sf1c's other rows come from runs/sf1c/sweep.jsonl (same machine, seeds and episodes).
- 27 Dec ~06:30: **sf4a ckpt 300** (Studio, seed 11, 256): mgate_hard s = 0.5 / 1: 12.9 / 13.7 % (sf1c 600: 12.5 / 10.9); everything2
  66.4 / 65.6 (sf1c 69.9 / 68.8). Imitation still on (0.02 at this point). Far from 24; as hgu2 at the same stage.

### 27 Dec 2026 ~07:30 AEDT: sf4a sweep: **fails on sliding gates** (results/safety/sweep_sf4a_m1max.jsonl; sf1c rows from sweep_m1max.jsonl; M1 Max)

| set | sf1c 600 s = 0 / 0.5 / 1 | sf4a 600 s = 0 / 0.5 / 1 |
|---|---|---|
| mgate_hard (2 seeds, 512) | 10.5 / 11.6 / 11.2 | 12.5 / 12.9 / 14.0 |
| mgate (2 seeds, 512) | 62.4 / 62.9 / 61.6 | 60.5 / 65.1 / 65.9 |
| old_hard (2 x 512) | 93.7 / 95.8 / 95.8 | 93.9 / 95.4 / 95.9 |
| everything2 (2 x 512) | 66.7 / 68.3 / 69.0 | 62.9 / 66.3 / 69.2 |
| level (2 x 512) | 99.3 / 99.8 / 99.8 | 98.9 / 99.5 / 99.8 |
| gen2, s = 0 / 1 | 85.5 / 90.6 | 85.0 / 90.8 |
| hard | 64.1 / 69.7 | 65.4 / 69.3 |
| hairpin | 71.7 / 75.8 | 68.2 / 74.2 |
| mloop | 82.2 / 81.8 | 80.3 / 83.2 |
| ldl | 76.0 / 77.5 | 72.3 / 77.0 |
| hgate | 12.7 / 20.5 | 15.2 / 19.5 |
| movers | 76.8 / 76.8 | 70.9 / 75.4 |

- mgate_hard 12.9 / 14.0 at s = 0.5 / 1 (pass mark 24); ckpt 400 / 500 12.5-15.2. Gate pass rate on mgate_hard 0.69 -> 0.73; crashes
  are still mostly HIT_GATE (~300 of 512 at every s, both teachers).
- Everything else holds at s = 1 (within 2 points of sf1c: hairpin -1.6, movers -1.4, hgate -1.0, others level or better); level
  chatter 0.0223 / 0.0217 at s = 1; knob effect kept (level s/gate 0.658 -> 0.714, throttle 0.502 -> 0.287). s = 0 loses a little
  more than sf1c's s = 0 on everything2 (-3.8), movers (-5.9), ldl (-3.7).
- Same outcome as elements2's hgu2c (15-17) and hgu3 (20.6): in the hgd4c lineage, oracle imitation plus a 0.4-0.6 sliding-gate share
  gives +3 to +5 on mgate_hard, not the hgm line's +9 to +13. The hgm line also had the fast speed rewards (r_gate_fast / r_lap_fast,
  r_time 0.03) and many more sliding-gate iterations (hgm2 -> hgm5, >2000). Not a pass; M1 Max idle.

### 27 Dec 2026 07:34 AEDT: sf4b, long training without imitation (coordinator: test whether length, not imitation, gave the hgm line its sliding gates)

- runs/sf4b/cmd.sh (M1 Max, PID 77115): continues sf4a 600 for 1200 iterations, sf4a's mix (sliding gates 0.4, hgm ranges), motion
  inputs, knob and rewards; no imitation, no demo starts; lr 1e-4 decaying from iteration 600 of this run, std continues (no reset),
  final 0.08; seed 402. Started 07:34, ~3.7 s per iteration: ETA ~09:10. Log checked: no graft, no BC, lr 1e-4.
- runs/sf4b/watch.sh (PID 77137) does the checks by itself: mgate_hard (whole set, seeds 11 + 12, s = 0.5 / 1) on ckpt 300 / 600 /
  900 / 1200 -> runs/sf4b/check.jsonl and check.log; at ckpt 600, if the better of s = 0.5 / 1 is under 16 %, it writes
  runs/sf4b/STOPPED and stops training (coordinator's rule). Then the full sweep on the checkpoint with the best mean mgate_hard ->
  runs/sf4b/sweep.jsonl, SWEEP_DONE naming it. (Score parsing tested on sf4a's rows: 13.96 best -> would stop.)
- Note: this tests length only. The hgm line also had the fast speed rewards (r_gate_fast / r_lap_fast / r_time 0.03), which sf4b
  does not have.
- 08:08: **sf4b ckpt 300**: mgate_hard (2 seeds) best of s = 0.5 / 1 16.2 %, mean 16.0 % (sf4a 600: 12.9 / 14.0). Gate pass rate
  0.74-0.76 (sf4a 0.73). Rising ~+2.5 per 300 iterations without imitation.
- 08:34: **sf4b ckpt 600**: mgate_hard best of s = 0.5 / 1 20.2 %, mean 19.8 % (300: 16.2 / 16.0; sf4a 600: 14.0). Above the 16 % stop
  mark, so it continues; +4 per 300 iterations so far, now in the lr decay (from 600).
- 09:02: **sf4b ckpt 900**: mgate_hard best 22.75 %, mean 21.7 % (s = 0.5 / 1). Still rising (+2.5 per 300 now, in the lr decay).
- 09:27: **sf4b ckpt 1200** (end of training): mgate_hard best 22.7 %, mean 21.9 % - level with 900 (22.75 / 21.7) as the lr decayed to
  its floor. Trend 14.0 (sf4a 600) -> 16.2 -> 20.2 -> 22.75 -> 22.7. Full sweep on 1200 (best mean) started 09:27, ETA ~10:05.

### 27 Dec 2026 09:55 AEDT: sf3e, moving obstacles via motion inputs (driver48, M1 Pro)

- Merged the latest `safety` (51317be, incl. a193591: graft keep_last, BC knob fix) into elements-perf2 (ad15ce7). LOG.md conflicted only
  because both branches had appended entries; I kept both. Full suite: **574 passed**.
- sf3b 400's env_cfg has actor_motion False, so the sf line's actor never saw obstacle or gate velocities (only the critic, priv_obst_vel).
- actor_motion (env.py) appends, body frame, m/s / 5 clamped to ±2:
  - the velocities of the next two gates (sliding gates);
  - every obstacle slot's velocity (cylinders, boxes, bobbing boxes vertical).
  So it **does expose sliding-gate velocities too**; mg is kept at 0.05 anyway (main: students cannot use sliding gates).
- **sf3e** (runs/sf3e/cmd.sh):
  - from sf3b 400 with actor_motion=1; train.py grafted it in front of the knob ("zero-initialised new input columns: obs_norm.mean,
    obs_norm.var, actor.0.weight"; critic unchanged);
  - sf3b's mix with move 0.2 -> 0.25, vmove 0.35 -> 0.4, mg 0.05;
  - lr 5e-5 decaying from 150, no warm-up, 400 iterations, checkpoints every 100, seed 325.
- M1 Pro under the lock, ~3.7 s per iteration, ETA ~10:25. driver48 sweeps ckpt 300 / 400 on the Studio (same sets, s = 0 / 1, seeds 11/12).
- Pass rule (main's), against sf3b 400:
  - at s = 1, every set within 2 points, with chatter ≤ 0.026;
  - real gains on movers / movers_hard;
  - the knob still works.

### 27 Dec 2026 11:55 AEDT: sf3e sweep (Studio): **fails**; sf3b 400 stays; M1 Pro idle

Success %, s = 0 / s = 1, seeds 11/12:

| set | sf3b 400 | sf3e 300 | sf3e 400 | change at s = 1 (400) |
|---|---|---|---|---|
| old_hard | 96.0 / 97.0 | 94.9 / 95.5 | 95.6 / 96.4 | -0.6 |
| gen2 | 89.1 / 90.8 | 88.2 / 88.5 | 89.0 / 90.0 | -0.8 |
| everything2 | 67.7 / 69.5 | 65.2 / 65.9 | 67.3 / 68.8 | -0.7 |
| hgate | 18.8 / 20.5 | 17.3 / 19.8 | 18.6 / 21.8 | +1.3 |
| hgate2 | 61.7 / 61.7 | 58.5 / 56.4 | 62.9 / 61.0 | -0.7 |
| ldl | 80.2 / 82.3 | 78.1 / 77.6 | 78.3 / 77.9 | **-4.4** |
| movers | 74.6 / 76.9 | 72.9 / 71.7 | 73.2 / 75.0 | -1.9 |
| movers_hard | 63.9 / 65.2 | 59.2 / 64.5 | 61.8 / 66.3 | +1.1 |
| mloop | 83.7 / 84.8 | 80.1 / 80.3 | 82.3 / 82.1 | **-2.7** |
| hairpin | 74.6 / 78.2 | 71.1 / 73.8 | 72.4 / 76.7 | -1.5 |
| hard | 68.1 / 70.0 | 65.5 / 65.0 | 67.9 / 68.5 | -1.5 |
| chatter s = 1 (roll / pitch) | 0.021 / 0.021 | 0.020 / 0.021 | 0.021 / 0.020 | |
| level s per gate s = 0 / 1 | 0.692 / 0.761 | 0.691 / 0.754 | 0.687 / 0.752 | |

- **sf3e fails:**
  - no real gain on movers (-1.9) or movers_hard (+1.1, within noise);
  - ldl -4.4 and mloop -2.7 break the 2-point rule;
  - the knob still works and chatter is fine;
  - ckpt 300 dipped everywhere after the graft, and 400 had mostly recovered.
- Movers failures at s = 1 (sf3e 400): HIT_CYLINDER about 70 %, HIT_BOX about 20 %, HIT_GATE about 7 %.
- Context: the hgm / hgu lines had actor_motion on all along and also sat at movers_hard ~60-66 (hgm5n 63.0, hgu4 64-65). So velocity
  inputs alone do not seem to break the ~65 ceiling. A different lever is needed (e.g. a dodging oracle / space-time planner, or
  longer training with movers dominant), and that is main's call.
- **sf3b 400 stays the knob teacher.** The M1 Pro is idle (lock released).

### 27 Dec 2026 11:55 AEDT: sf3f, a long moving-obstacle run (driver49, M1 Pro)

- Main's lesson from sf4b: on the sf line, training length (not course share) was the lever for sliding gates (14 -> 22.7 over 1200 iterations).
- **sf3f** (runs/sf3f/cmd.sh):
  - from sf3e 400 (motion inputs already in, so no graft at load);
  - sf3b's mix with moving obstacles dominant: move 0.35, vmove 0.4; ldl 0.35, mloop 0.3, hairpin 0.12, hgate 0.45 as sf3b; mg 0.05;
  - k_smooth 0.55, lr 1e-4 decaying from 600, 1200 iterations, checkpoints every 100, seed 326.
- driver49:
  - checks ckpt 300 / 600 / 900 / 1200 on the Studio at s = 1, seed 11 (movers_hard, movers, ldl, mloop, level chatter), into
    results/safety/sweep_sf3f_checks.jsonl;
  - stop rule: at 600, if movers_hard at s = 1 is still ≤ 67, it stops the run and keeps the checkpoints;
  - then a full Studio sweep of the checked checkpoint with the best movers_hard + movers.
- Pass rule (main's), against sf3b 400:
  - movers_hard and movers clearly up;
  - every other set at s = 1 within 2 points;
  - chatter ≤ 0.026;
  - the knob kept.

### 27 Dec 2026 12:55 AEDT: sf3f stopped at the 600 rule (movers_hard 61.9 ≤ 67); M1 Pro idle

Checks at s = 1, seed 11 (Studio, results/safety/sweep_sf3f_checks.jsonl) vs sf3b 400 (same seed, s = 1):

| | movers_hard | movers | ldl | mloop | level chatter (roll / pitch) |
|---|---|---|---|---|---|
| sf3b 400 | 64.5 | 77.0 | 82.4 | 84.0 | 0.021 / 0.021 |
| sf3f 300 | 67.0 | 73.6 | 73.0 | 80.1 | 0.019 / 0.019 |
| sf3f 600 | 61.9 | 70.1 | 71.3 | 79.1 | 0.019 / 0.021 |

- **sf3f fails the stop rule:**
  - movers_hard at 600 is 61.9 (≤ 67), lower than at 300 and lower than sf3b;
  - movers fell too, and ldl (-11) and mloop (-5) are eroding despite sf3b's shares.
- Stopped by hand at ~iteration 610, after the 600 check. Checkpoints 100-600 are kept in runs/sf3f/; STOPPED marker set; M1 Pro lock released.
- **Mistake:** driver49's result lookup appended an extra 0 to the checkpoint name, so it logged -1 and its automatic stop rule read
  "continue". I caught it by hand at 12:50 and fixed the lookup in runs/el/driver49.sh. No full sweep: no checkpoint is a candidate
  (ckpt 300 has ldl -9).
- Conclusion: neither motion inputs (sf3e) nor longer training with movers dominant (sf3f) lifts movers on the sf line. Higher lr with
  movers dominant erodes ldl / mloop. sf3b 400 stays.

### 27 Dec 2026 13:55 AEDT: DodgePilot (space-time dodging oracle): far below sf3b, **parked**; self-imitation queued

- **Code:**
  - `pilot.obstacle_clearance`: exact signed clearance to moving / bobbing / rotated obstacles at known future times.
  - `pilot.DodgePilot`: every 50 ms, 81 candidates over the next 1.5 s, batched on the GPU:
    - lateral offsets up to ±3 m, vertical ±0.8 m, speed scales 0.5 / 0.75 / 1;
    - offsets fade out around gate passes, and an acceleration flyability penalty;
    - each candidate is checked against the obstacles of the previous / current / next leg; the cheapest clear one is tracked by
      Pilot's controller.
  - tests/test_dodge.py (3 tests, hand values). Full suite: 577 passed.
  - scripts/movers_oracle_eval.py has new modes `dodge` and `base`.
- **Prediction check:** just before every obstacle crash the predicted clearance was below the 0.17 m drone radius.
- **Feasibility** (M1 Pro, 256 courses, difficulty 0, seed 11; results/elements/movers_oracle_dodge.jsonl), success %:

| set | HGatePilot base (v 14) | DodgePilot v 10 | DodgePilot v 14 | old timing oracle | sf3b 400 (s = 1) |
|---|---|---|---|---|---|
| movers_hard | 7.4 (cyl 170, gate 19, box 47) | 14.1 | 14.8 (cyl 88, gate 48, missed 42, box 25, OOB 15) | 21.1 (128 courses) | 65.2 |
| movers | 11.7 (cyl 161) | 9.0 | 10.9 (cyl 95, gate 43, missed 49) | - | 76.9 |

- DodgePilot roughly halves cylinder crashes against the same pilot without dodging, but unwinding the offsets before gates adds gate
  hits / misses. The base scripted pilot itself is weak (it hits gates even at difficulty 0). **Parked** (main): no demos, no base-pilot rebuild.
- **Next** (main): self-imitation from sf3b 400 (scripts/record_self_demos.py, runs/sf3/self_demos.sh):
  - 512 fresh layouts (movers / movers_hard settings, seeds 4100+), 16 noisy tries each at s = 1 / 0.5, on the M1 Pro under the lock;
  - statistics are reported before any training.

### 27 Dec 2026 14:10 AEDT: self-imitation statistics (sf3b 400, M1 Pro; runs/self_demos/m1, 273 flights saved, not yet used)

512 fresh layouts (256 movers, 256 movers_hard settings; seeds 4100-4107). Each layout: one deterministic flight at s = 1, plus 16 noisy
tries (std 0.08, alternating s = 1 / 0.5), each with its own physics draw (difficulty 1).

| | movers | movers_hard | both |
|---|---|---|---|
| deterministic fails | 62 / 256 (24 %) | 94 / 256 (37 %) | 156 |
| failing layouts with ≥ 1 noisy success of 16 | 55 (89 %) | 87 (93 %) | 142 (91 %) |
| noisy success rate on failing layouts | 45.9 % | 37.1 % | 40.6 % (s = 1: 42.0 %, s = 0.5: 39.2 %) |
| failing layouts with 0-3 / 4-7 / 8-11 / 12-15 / 16 successes | 16 / 15 / 17 / 11 / 3 | 30 / 33 / 18 / 13 / 0 | |
| deterministic crash | cyl 39, box 18, gate 4 | cyl 75, box 15, gate 3 | |
| successes: line / timing / same | 144 / 152 / 159 | 194 / 163 / 201 | 338 / 315 / 360 |

- "line": the success's path stays more than 0.5 m from the deterministic crash point (median closest approach 0.9 m).
  "timing": the same place more than 0.15 s earlier or later. "same": the same place and time, so physics or noise.
- **Reading:**
  - Most deterministic failures are not systematic to the layout. The same layouts succeed ~40 % of the time with noise and another
    physics draw (overall ~63-77 %).
  - About a third of the rescues take a visibly different line; two thirds are timing or same-place luck.
  - Only ~46 of 156 failing layouts are hard for the policy (≤ 3 of 16).
  - Caveat: the deterministic flight and the tries use different physics draws, so a failing layout partly reflects its own draw.
- No training until main decides (self-imitation would mostly filter-clone the policy's own ordinary flights; the "line" third and the
  hard layouts are where it could teach something).

### 27 Dec 2026 14:15 AEDT: sf3g, self-imitation of sf3b's "different line" successes (driver50, M1 Pro)

- **Code:**
  - train.py `--bc-knob-info`: each recorded flight is imitated at the knob it was flown at (flight.info["knob"]), not one fixed value.
  - record_self_demos.py `--keep-cls`: save only successes of the given classes.
  - Smoke run on the Studio (2 iterations, 256 envs): demo starts, behaviour cloning (knob values 0.5 / 1.0) and the run all work.
- **Data** (on the M1 Pro): re-record of the same 512 layouts and seeds, keeping every "line" success (up to 16 per layout) ->
  runs/self_demos/line. runs/sf3g/weight.py links hard layouts' flights (≤ 3 / 16) twice -> runs/self_demos/line_w.
  The first pass saved only the first 2 successes per layout (84 of them "line"); the full set should be ~338.
- **sf3g** (runs/sf3g/cmd.sh): from sf3b 400, sf3b's mix, rewards and knob (k_smooth 0.4); imitation weight 0.04 falling to 0 by
  iteration 240 (60 %); 10 % demo starts; lr 5e-5 decaying from 150; 400 iterations; seed 327. ckpt 300 / 400 are swept on the Studio.
- Pass rule against sf3b 400 (Studio, s = 0 / 1, seeds 11/12). If movers / movers_hard do not rise beyond noise, the movers line is closed for now.
- 27 Dec ~14:25: the owner paused Studio GPU work. driver50's Studio sweeps are disabled (runs/el/evals50/300.done and 400.done
  markers; the driver now only pulls files). The sweep moves to the M1 Pro instead (runs/sf3g/sweep_m1pro.sh, queued there): after sf3g's
  training it takes the lock and sweeps sf3b 400, sf3g 400 and sf3g 300 on that one machine (s = 0 / 1, seeds 11/12, the sf3 sets) ->
  results/safety/sweep_sf3g_m1pro.jsonl. Test sets copied there.

### 27 Dec 2026 17:00 AEDT: sf3g sweep (M1 Pro): **fails; movers line closed for now**

Success %, s = 0 / s = 1, seeds 11/12, all on the M1 Pro (results/safety/sweep_sf3g_m1pro.jsonl; sf3b 400 re-swept there, within
±0.1 of its Studio numbers):

| set | sf3b 400 | sf3g 300 | sf3g 400 |
|---|---|---|---|
| old_hard | 96.0 / 97.0 | 95.1 / 96.8 | 96.0 / 97.5 |
| gen2 | 89.1 / 90.8 | 88.6 / 89.6 | 88.9 / 90.7 |
| everything2 | 67.7 / 69.6 | 66.5 / 68.6 | 66.5 / 68.1 |
| hgate | 18.8 / 20.5 | 17.1 / 18.6 | 16.9 / 19.0 |
| hgate2 | 61.7 / 61.7 | 58.0 / 60.7 | 59.8 / 60.4 |
| ldl | 80.2 / 82.3 | 79.5 / 80.7 | 80.1 / 80.6 |
| movers | 74.6 / 76.9 | 73.6 / 73.9 | 74.7 / 76.6 |
| movers_hard | 63.9 / 65.2 | 61.1 / 64.0 | 62.0 / 63.2 |
| mloop | 83.7 / 84.9 | 82.0 / 84.2 | 82.3 / 85.0 |
| hairpin | 74.6 / 78.2 | 71.4 / 76.6 | 73.9 / 77.5 |
| hard | 68.1 / 70.0 | 67.0 / 69.0 | 67.3 / 69.5 |
| chatter s = 1 (roll / pitch) | 0.021 / 0.021 | 0.019 / 0.021 | 0.019 / 0.020 |

- **sf3g fails:** movers -0.3 and movers_hard -2.0 at s = 1. Everything else is within 2 points (slightly lower), and the knob still works
  (level s per gate 0.700 / 0.774 at s = 0 / 1).
- Self-imitation of 338 "different line" successes does not move the moving-obstacle sets.
- **Movers line closed for now** (main's rule). None of these lifts movers / movers_hard above sf3b 400 beyond noise:
  - course share (sf3a-d);
  - motion inputs (sf3e);
  - long training with movers dominant (sf3f);
  - a scripted space-time dodging oracle (DodgePilot, 15 % feasibility);
  - self-imitation (sf3g).
  Per the self-imitation statistics, most of sf3b's movers failures are stochastic (the same layouts succeed ~40 % of the time with noise).
- **sf3b 400 stays the knob teacher.** The M1 Pro is idle (lock released).

### 27 Dec 2026 17:40 AEDT: horizontal gates in the sf3b lineage: diagnosis; sf3h started (driver51, M1 Pro)

Diagnosis of sf3b 400 at s = 1 on the hgate set (Studio, seeds 11 / 12; scripts/hgate_diag.py with new --safety and course-level fields;
results/elements/hgate_diag_sf3b.jsonl):

- **The hgate set is mostly a dive set:**
  - 330 of 512 courses contain a diving horizontal gate; sf3b passes 4 of 609 diving gates reached (0.7 %);
  - success on those courses is 0.0 / 0.3 %; failed courses stop at the dive gate 306 / 299 times (of 404 / 410 failures).
  - Dives were parked by the owner; the hgd / DiveExpert lines reached at most 6-8 %.
- **Climbs are mostly solved:**
  - 182 climb-only courses: success 59.3 / 55.5 %; climbing gates passed 253 / 309 and 255 / 308 (82 %);
  - failures at the climb gate (~55 per seed): HIT_GATE 53, HIT_GROUND 33, HIT_CYLINDER 20 (both seeds together);
  - the other ~50 per seed fail at ordinary gates.
- **Systematic vs chance** (climb-only courses, seed 11 vs 12, two physics draws): both succeed 88, both fail 61, one of the two 33. So
  about a third of climb-only courses fail systematically.
- **Ceiling without dives:** climb-only courses are 35.5 % of the set. hgate +5 points (to ~25.5) needs climb-only success
  ~57 % -> ~72 %, or some dives.
- **sf3h** (runs/sf3h/cmd.sh):
  - from sf3b 400 with sf3b's rewards, knob (k_smooth 0.4) and mix, except horizontal gates on 0.6 of courses (was 0.45) and climbing
    0.7 of them (was 0.35: sf3b already trains mostly on dives and passes none);
  - lr 5e-5 decaying from 150, 400 iterations, seed 328, on the M1 Pro under the lock;
  - then ckpt 400 / 300 are swept there, against sf3b 400's M1 Pro rows (results/safety/sweep_sf3g_m1pro.jsonl).
- The M1 Max was checked and has nothing running (not used; it may go to the student's s4r).
- 27 Dec ~17:50, main: dives stay parked. **New pass rule for sf3h** (s = 1, one machine):
  - climb-only hgate course success at least +8 points over sf3b (Studio 59.3 / 55.5; re-measured on the M1 Pro);
  - hgate2 not lower than sf3b;
  - every other set within 2 points;
  - chatter ≤ 0.023.
  Also report the climbing-gate pass rate. runs/sf3h/diag_m1pro.sh, queued on the M1 Pro after the sweep, runs hgate_diag for sf3b 400 and
  sf3h 400 / 300 there (seeds 11 / 12). If sf3h passes, it goes to the student line as the knob teacher candidate.

### 27 Dec 2026 19:15 AEDT: sf3h results (M1 Pro, one machine): **just misses**; sf3i (continuation) started (driver52)

Climb-only hgate courses and climbing-gate pass rate at s = 1 (scripts/hgate_diag.py, M1 Pro; results/elements/hgate_diag_m1pro.jsonl;
sf3b's M1 Pro numbers are identical to its Studio ones):

| | climb-only success s11 / s12 (mean) | climbing gates passed | hgate | hgate2 (s = 1) |
|---|---|---|---|---|
| sf3b 400 | 59.3 / 55.5 (57.4) | 508 / 617 (82.3 %) | 21.1 / 19.9 | 61.7 |
| sf3h 300 | 62.1 / 64.3 (63.2, +5.8) | 527 / 620 (85.0 %) | 22.3 / 23.2 | 63.7 |
| **sf3h 400** | 63.2 / 67.0 (65.1, **+7.7**) | 549 / 621 (**88.4 %**) | 22.5 / 23.8 | **67.0** |

Sweep at s = 1, sf3h 400 vs sf3b 400 (M1 Pro, seeds 11/12):
- old_hard 97.8 (97.0); gen2 91.5 (90.8); everything2 70.4 (69.6); ldl 82.6 (82.3); movers_hard 65.6 (65.2); hard 70.6 (70.0);
  mloop 84.0 (84.9); hgate 23.1 (20.5);
- **movers 74.6 (76.9, -2.3), hairpin 76.0 (78.2, -2.2)**;
- chatter 0.020 / 0.021; the knob holds (level s per gate 0.689 / 0.750).

- **sf3h 400 misses narrowly:** climb-only +7.7 (rule +8), and movers / hairpin 0.3 / 0.2 past the 2-point margin. hgate2 +5.3 and
  climbing-gate passes 82 -> 88 % are clear gains. Not sent to the student line.
- **sf3i** (runs/sf3i/cmd.sh): continuation of sf3h 400 with the same horizontal-gate push, moving obstacles 0.2 -> 0.25 and hairpins
  0.12 -> 0.16 to win those back; lr 4e-5 decaying from 100, 300 iterations, seed 329. On the M1 Pro: sweep of 300 / 200, then the hgate diag.

### 27 Dec 2026 (AEDT): sf3i result, horizontal-gate line FAILS the climb-only +8 rule

All on the M1 Pro, s=1, seeds 11 / 12 (sweep_sf3g_m1pro.jsonl, hgate_diag_m1pro.jsonl). Rule vs sf3b 400: climb-only >= 57.4 + 8,
hgate2 >= 61.7, others within 2, chatter <= 0.023.

| ckpt | climb-only 11 / 12 (mean) | climbing gates | hgate2 | worst other set (s=1) | chatter |
|---|---|---|---|---|---|
| sf3b 400 | 59.3 / 55.5 (57.4) | 508/617 82.3% | 61.7 | - | 0.021 |
| sf3h 400 | 63.2 / 67.0 (65.1, +7.7) | 549/621 88.4% | 67.0 | movers -2.3, hairpin -2.2 | 0.021 |
| sf3i 300 | 63.7 / 58.2 (61.0, +3.6) | 530/623 85.1% | 64.2 | movers -1.3 (all within 2) | 0.022 |
| sf3i 200 | 59.9 / 51.1 (55.5, -1.9) | 473/608 77.8% | 61.4 | movers_hard -2.0, hard -2.1 | 0.022 |

- sf3i bought back movers / hairpin but lost the climb gain; seed 12 dropped 67.0 -> 58.2. No checkpoint passes; nothing sent to the student line.
- sf3i also weakened the fast end of the knob (s=0): everything2 63.6 vs 67.7 (sf3b), movers_hard 58.6 vs 63.9, hairpin 68.8 vs 74.6.
- sf3h 400 stays the best horizontal-gate checkpoint (narrow miss). sf3b 400 stays the knob teacher. M1 Pro lock released; sf3i ckpts copied to runs/sf3i/.

### 27 Dec 2026 21:44 (AEDT): sf3j started (coordinator's go)

- **sf3j** (runs/sf3j/cmd.sh): low-lr polish of sf3h 400, keeping its horizontal-gate mix (hg 0.6, climbing 0.7); moving obstacles
  0.2 -> 0.225, hairpins 0.12 -> 0.145; lr 2.5e-5 decaying from 50, 200 iterations, save every 100, seed 330. M1 Pro under the lock
  (ENVS 2048, RSS 13, BANK 4096), driver53. Then sweep of ckpt 200 / 100 at s 0 / 1, and hgate climb-only diag at s 1 and s 0 (with an
  s 0 baseline for sf3b 400), seeds 11 / 12, all on the M1 Pro.
- Pass rule: current rule at s=1 (climb-only >= 65.4, hgate2 >= 61.7, others within 2, chatter <= 0.023) and at s=0 nothing more than
  2 points below sf3b 400. If it fails and sf3h 400 still looks best, report and stop.

### 27 Dec 2026 23:30 (AEDT): sf3j FAILS; horizontal-gate line stopped, sf3h 400 still the best (narrow miss)

M1 Pro, seeds 11 / 12. Climb-only = hgate courses without a dive gate (hgate_diag).

| ckpt | climb-only s=1 (mean) | climbing gates s=1 | climb-only s=0 (mean) | hgate2 s=1 | worst other set s=1 / s=0 vs sf3b | chatter s=1 |
|---|---|---|---|---|---|---|
| sf3b 400 | 59.3 / 55.5 (57.4) | 508/617 82.3% | 51.6 / 53.3 (52.5) | 61.7 | - | 0.021 |
| sf3h 400 | 63.2 / 67.0 (65.1, +7.7) | 549/621 88.4% | not run | 67.0 | movers -2.3 / movers -1.9 | 0.021 |
| sf3j 200 | 62.1 / 61.0 (61.6, +4.2) | 522/620 84.2% | 45.1 / 50.5 (47.8, -4.7) | 66.8 | movers -0.7 / hgate -1.6 | 0.021 |
| sf3j 100 | 58.2 / 59.3 (58.8, +1.4) | 505/603 83.7% | 54.4 / 61.5 (58.0, +5.5) | 64.8 | movers -2.0 / movers_hard -1.3 | 0.021 |

- Neither sf3j checkpoint meets the climb-only +8 at s=1 (needs >= 65.4). All sweep sets at s=0 and s=1 are within 2 of sf3b,
  chatter is fine, hgate2 passes. As with sf3i, any extra moving-obstacle/hairpin weight on top of sf3h gives back the climb gain.
- sf3h 400 remains the best horizontal-gate checkpoint (+7.7, movers -2.3, hairpin -2.2). Per the coordinator, stopping here; the
  decision on accepting sf3h's narrow miss is the coordinator's. sf3b 400 stays the knob teacher. M1 Pro lock released.

### 28 Dec 2026 (AEDT): coordinator accepts sf3h 400 as a candidate student teacher; horizontal-gate line paused

- Decision (coordinator): sf3h 400's misses (climb-only +7.7 vs +8, movers -2.3, hairpin -2.2 at s=1) are 0.2-0.3 points, inside
  noise; every s=0 set is within 2 of sf3b 400. It goes to the student line as a candidate knob teacher; the student is the real test.
- Copied to runs/teachers/sf3h_00400.pt, md5 ccf3eb7f9f95387e5a0b62f8a4eb8885 (same on the M1 Pro copy).
- s=0 climb-only diag on the M1 Pro (seeds 11 / 12): sf3h 400 54.4 / 51.6 (mean 53.0), climbing gates 460/600 76.7 %; sf3b 400
  51.6 / 53.3 (52.5), 464/607 76.4 %. So at s=0 it is level with sf3b on climbs; the climb gain is at s=1 only.
- Horizontal-gate teacher line pauses here. Dives stay parked until the owner answers. M1 Pro lock released, machine idle.

### 28 Dec 2026 00:00 (AEDT): owner videos and the 28 Dec daily reel

- M1 Pro (lock held, then released), driver54: `scripts/hgate_climb_media.py` (new) -> `media/hgate_climb_sf3h_400_20261228/`:
  three sf3h 400 climb-only successes at s=1 (real time + 0.5x), sf3b 400 (crash at gate 1) vs sf3h 400 (11.89 s) on course 117, and
  sf3h s=0 (14.04 s) vs s=1 (16.07 s) on course 94. Render-run climb-only success (seed 11): sf3h s=1 63.2, sf3b s=1 59.3, sf3h s=0 54.4,
  identical to the diag. `scripts/elem_media.py` gained --safety / --tag; sf3b 400 at s=1 -> `media/sf3b_400_elements_20261228/`
  (ldl, mloop, hairpin, mgate, movers successes).
- Reel `media/daily_reel/reel_20261228.mp4` (2:55, 16 clips + 7 cards; builder runs/el/reel_20261228.py, Studio nice 15) and
  README_20261228.md. All media copied into the main repo with cp -n; nothing overwritten.
