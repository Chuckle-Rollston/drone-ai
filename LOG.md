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

## 2026-12-18 10:15 - tilted and horizontal gates, branch worktree-agent-ae212113065ec7e23 (from 82504d8)
- Gates have a tilt (pitch about their own horizontal axis): +90 deg is a horizontal gate flown upwards, -90 downwards. One convention, `course.to_gate` / `gate_axes`, used by the gate rules, frame collisions, observed corners, targets beyond the finish, renderer, signs and map. Miss rules on tilted gates also limit the in-plane distance (times |sin tilt|), so being high above a horizontal gate is not a miss when far from it. Signs of steep upward gates lie beyond the far edge.
- Tilt 0 is bit for bit the old code: fingerprints of rollouts (teacher, two-gate, long, marked, course file) and renders, made with 82504d8 (tests/golden.py, tests/data/tilt0_golden.json), match exactly, also the compiled MPS renderer (same checksums). Old course files reproduce byte for byte. Renderer cost with 12 gates: +2 to +4 %, no extra Metal buffer.
- Courses: chimney, dive, stairwell, loop; random long courses with `tilt_share` (times difficulty, inner gates only, 30-90 deg, half exactly horizontal). Horizontal gates stand 2.8-5 m high; first gate and finish upright; obstacles keep 3 m more of a tilted gate's corridor free. The rule check refuses tilted ends, tilts beyond 90 deg and heights outside the tilt's range.
- Feasibility (scripts/tilt_feasibility.py, scripted pilot dronerl/pilot.py, no learning): all four shapes flown at 6, 10, 14 m/s caps with at most 4.4 g of the 6 g; 32 random courses with every inner gate tilted (206 tilted gates): no crash or miss at all, only timeouts of the slow pilot. Physics limits: a climb is stopped by gravity alone, so an upward gate at 5 m must be passed below ~7 m/s vertical; dive pull-outs allow 15 m/s at 2.8 m.
- Start checkpoint runs/t1_start.pt = copy of l1a best (iteration 2500, 85.8 % on the training eval). Held-out seed 4242, 200 episodes, CPU: untilted 93.5 %; tilted share 0.3: 24.0 % (115 of the failures are frame hits at steep gates); chimney, dive, stairwell, loop files: 0 % (50 each). results/tilt_baseline_t1_start.json.
- Queued t1a: `scripts/after_all.sh 62326 scripts/tilt_runs.sh` waits for the path-reward queue and any other training, then 1500 iterations from t1_start at difficulty 1 with tilted share 0.05 -> 0.3 (+0.05 when the success EMA > 0.6), timeout charged like a crash (r_timeout=30, against hovering), selection eval on the 0.3 mix; then tilt_compare on 1000 episodes and replays of loop and chimney. Chain tested end to end with dummy processes.

## 2026-12-18 12:40 - power loops and tight spirals (same branch), added to the queued t1a
- Power loop: a course lists one upright gate twice in a row (or, `powerloop_side`, the gate 2.4-4 m beside it next). Rules (course.py): a gate within `loop_dist` 5 m of the previous one is a loop leg; "behind" counts from 8 m instead of 2 m; crossing the plane backwards anywhere lower than the frame top (round the side instead of over) is a miss; on the side variant the first gate again is a miss. Observation window: the gate's own heading (the two-gate frame needs a direction, the leg has none). Renderer and map draw a repeated gate once (ring and both numbers on the map, caption counts loops). No obstacles on loop legs; the loop's top must fit under the ceiling.
- Tight spiral: 4-7 legs of 6.4 m round a 5 m circle, 80 deg a gate, 0.49 m height a gate (2.2 m a turn) in random courses, 0.4 m in the shape files (two full turns below 5 m); gates pitched along the climb (4-5 deg). Gate roll (banking toward the centre) does not exist in the yaw+tilt convention; not added.
- Rule check: loop legs leave the leg rules; legs shorter than leg_min are "tight" (>= 5 m, turns up to 100 deg, 1.6 m 3D clearance to other legs, gates up to 5 m); ordinary legs next to a spiral may pass over each other with 2.5 m 3D clearance. The random sampler draws spirals (`spiral_share`) and loops (`loop_share`), both times the difficulty, and drops them from a course where they do not fit after 3 retries. 400 random courses at full shares: no rule broken. With both shares 0 the sampler is untouched (golden test still bit for bit; old course files byte-identical).
- Cost: a bank of 16384 courses takes ~4.5 s on MPS with loops/spirals instead of ~1.6 s (every 2400 steps).
- Scripted pilot: loops as a vertical circle (r 1.8 m, lower under a low ceiling), thrust may point down there and heading held; attitude now built from the lateral axis (no singularity over the top). powerloop, powerloop_side, spiral_tight_up/down: 100 % at 6/10/14 m/s caps, <= 4.6 g, inverted over the top (uprightness -1.0, 5.6 m high). 32 random loop/spiral courses: 100 % at 6 m/s, 88 % at 10 and 14 (4 frame hits; the pilot saturates at 6 g there). Numbers: a loop at v needs radius >= v^2/(5 g) at the bottom (2.0 m at 10 m/s) and >= sqrt(g r) over the top; under the 8 m ceiling a gate at 1.8 m allows r <= 2.9 m, at 4 m r <= 1.8 m. Clip media/tilted/powerloop_scripted_pilot.mp4.
- Found while checking: tilt_compare and tilt_feasibility counted gate passages after an episode had ended (evaluate keeps stepping); fixed with the live mask. The earlier "steep passages" figure in results/tilt_baseline_t1_start.json is inflated by that; success and failure counts were right. New baseline results/tilt_baseline_t1_start_loops.json (seed 4242, 200 episodes, CPU): untilted 93.5 %, tilted 0.3 24 %, loops 5 %/spirals 30 % mix 67 %, powerloop 0 % (47 of 50 missed: it flies on), powerloop_side 0 %, spiral_tight_up 30 %, down 20 %. Its few completed loop legs all went over the frame (1.4-3.4 m above the centre, partly inverted), none round the side.
- t1a (still queued, PID 74609, not started) now trains with `--loops 0.05 --spirals 0.3`, raised in step with the tilted share (1/6 of the targets at the start), selection eval on the full mix, the comparison adds the loop/spiral mix and the four new course files, and films powerloop, powerloop_side, spiral_tight_up as media/tilted/<course>_t1a.mp4 (a failure film when nothing succeeds). Chain re-tested end to end on CPU (2 iterations, 256 envs; outputs deleted).
