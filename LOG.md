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
