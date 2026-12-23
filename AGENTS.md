# AGENTS.md

Guide for coding agents working in this repository. It describes what the project is, how the code fits together, the
rules the code relies on, how to run things, and where the work stands. Human-facing docs: `README.md` (commands),
`REPORT.md` (results and limits), `LOG.md` (dated diary of every run and mistake), `docs/DESIGN.md` (module contracts).

## What this project is

Reinforcement learning for drone gate racing, entirely in simulation. A neural policy flies a simulated 0.75 kg,
5-inch FPV quadcopter through gate 1, past up to six obstacles, through gate 2, and then has to brake to a controlled stop.
A later extension adds long courses with 3 or more gates (branch `long-courses`).

Everything is one small pure-PyTorch codebase (package `dronerl/`): physics simulator, course geometry and collision checks,
environment, PPO learner, batched ray-cast camera, camera-based student, video replays, and demonstration import.
It runs on Apple Silicon GPUs (MPS). It should also run on CPU and CUDA; CUDA has never been tested. Isaac Gym/Sim was rejected
because it needs an NVIDIA GPU.

Training happens in two stages:
1. **Teacher (stage 1):** PPO on privileged state (exact pose, velocity, gate corners, obstacle geometry), with an asymmetric
   critic that also sees wind, time and difficulty. A curriculum raises difficulty from an empty course to full randomisation.
2. **Student (stage 2):** a CNN + GRU that sees only a 96 px camera image, the IMU and its own previous action. It is
   distilled from a "camera-friendly" teacher with DAgger.

## Current status (18 Dec 2026, afternoon)

| Checkpoint | Input | Success (full difficulty) | Avg lap |
|---|---|---|---|
| `checkpoints/teacher.pt` (run s1k) | privileged state | 96.0% (10k episodes) | 1.73 s |
| `checkpoints/teacher_vision.pt` (s1v) | same, trained to keep the gate in view | 96.0% (5k) | 1.74 s |
| `checkpoints/student.pt` (s2b) | camera + IMU | 78.6% (4k), levelled off | 1.72 s |
| `checkpoints/teacher_long.pt` (l1a, branch `long-courses`) | privileged state, long courses | 86.9% on 3–12 gates (4k); 79.7% on 12, 60.5% on 24 gates | 0.88 s per gate |
| `checkpoints/teacher_fast.pt` (s1h) | older teacher | 84.7% | 1.81 s |
| `checkpoints/teacher_s1i.pt` (s1i) | older teacher | ~89% | 1.90 s |

Known weaknesses (details in REPORT.md): both two-gate policies depend heavily on the assumed drag model (the student drops to 42–45%
with half or double drag). The student crashes in about one flight in five and scores 0% on long courses. PPO fine-tuning of
behaviour-cloned policies has always made them worse, for reasons not yet established. Nothing has been tested on hardware. The
README's from-scratch training command has never been run end to end; the shipped teachers came from chains of resumed runs.

`teacher_long.pt` specifics: it has largely forgotten the two-gate course (36.6%); it never flies between obstacles (see Known problems);
under the new physics randomisation (latency walk + thrust-to-weight 3–10) it falls to 55%; at a fixed 50 ms latency 71%.
Each course type therefore needs its own teacher when distilling (`teacher_vision` two-gate, `teacher_long` long courses).

**Work in progress (18 Dec afternoon).** Everything below is on agent branches, not merged. Check `pgrep -fl scripts/` (and the
other machines, see Machines) before starting GPU work; LOG.md in each worktree has the details.
- Gap fix (worktree `agent-a59baf81121dc9d1a`): runs l1d–l1i, none works yet; next is a scripted route-tracking controller as a
  behaviour-cloning teacher. See Known problems.
- Tilted/horizontal gates, power loops, tight spirals (worktree `agent-ae212113065ec7e23`): run t1a started 14:38 on the Mac Studio.
- Numbered gates + gate counter + pass detector student (worktree `agent-a28e3b679957f2a59`): run s2e on the M1 Max, ETA ~22:15.
- Path-length reward test p1 (worktree `agent-a0be78ec7def1a8a4`): seed 0 runs here, seed 1 repeats on the M1 Pro.
- New obstacle encoder + physics randomisation (worktree `agent-abf8d59ab7ad92b4f`): l1b finished, worse than teacher_long except
  under the new randomisation (76.6% vs 55.4%); not merged. Its physics commit 48ca5ab (`--phys`) is used by other branches.
- Live flying with the owner's RC radio (Jumper T-Lite, ELRS/EdgeTX, acro) and learning from human flights (worktree `agent-a5e3a593097417757`).

## HANDOFF: runs in flight (written 20 Dec 2026 ~21:30 AEDT, before a usage-limit pause)

The owner's plan is a **teacher chain**. One teacher learns course types one after another on the laptops: power loop (p3d, done), then split-S (now), then gate pairs/decoys (proposed; ask the owner first). Each stage fine-tunes from the previous teacher, with a mix of all earlier course types so nothing is forgotten. The Studio distils the student from each finished teacher, always continuing from the latest student and never restarting. Don't train separate nets and merge their weights.

**To pick up:**
1. Run `pgrep -fl scripts/` here, and `ssh <host> pgrep -fl scripts/` on the M1 Max and M1 Pro.
2. Read the LOG.md at the end of the worktree named below; it has exact commands, PIDs and results.

The agent watchers die with the session, so check by hand when a run's PID has exited.

**1. Student s2j: Studio, worktree `agent-a5aaf869be755e038`, branch commit 16d4d2e.**
- PID 48166 (`scripts/distill.py --name s2j`). Started 20:44; training ends ~00:30.
- `runs/s2j/after.sh` then evaluates best.pt (ETA ~01:30):
  - on the pl3 sets: `results/pl3/*.pt`, family.pt, via `scripts/pl3_eval.py`, seeds 11/12;
  - on two-gate, long, gen-2 and gaps;
  - the loop rate per 100-iteration checkpoint.
- Starts from `runs/s2i/remote/best.pt`, the best student so far. Teacher: `runs/teachers/p3d_ckpt_01200.pt`.
- Mix: gen-2 + old 0.5, gaps 0.15, tilt 0.2, pl3 0.4. No gate pairs or decoys, because p3d never learned them.
- s2i baseline: pl3 success 0%, loop 0%; control 13.7 / 11.5%. Other s2i numbers are in `results/s2h_s2i_compare.json`.
- **Next:**
  - compare s2j with s2i;
  - if any loops are completed, make a real-time video with the student-view panel in a NEW folder, `media/student_powerloop/`;
  - when the split-S teacher passes, continue from s2j's best with that teacher, adding split-S to the mix.

**Update 21 Dec ~00:20: s2j finished (best.pt = iteration 500).**
- Power loops completed 0% → 23–27% (pl3 and family sets, Studio, seeds 11/12). Video: `media/student_powerloop/power_loop_success.mp4`.
- Two-gate, long, gen-2 and control held; gaps fell 3–5 points.
- s2k started 00:21 (Studio PID 59071): from s2j last, p3d, gap_share 0.2, warm 0, lr 1.5e-4. Iteration 300 at ~01:55; ends ~03:30; `runs/s2k/after.sh` evaluates by ~04:30. If it is stopped for s2l, a STOPPED file in runs/s2k makes after.sh skip.
- s2k was then asked to continue from s2j last.pt with p3d for another 600 iterations. When the split-S teacher passes, stop s2k after iteration ~300 and start s2l from s2k's latest with that teacher.

**2. Split-S teachers sp1a/sp1b/sp1c: worktree `tilt2`, branch `tilt2`, element commit 1fdcf73, 389 tests pass.**
- All fine-tune from `runs/p3d/ckpt_01200.pt`: 4096 envs, 1200 iterations, --save-every 100, pl3_shape + loop_shape on. Started 20:38; ETA 00:00–00:30.
- Machines and shares:
  - sp1a: M1 Max (`charles@Noahs-MacBook-Pro.local`), split 0.4, ramped over 300 iterations;
  - sp1b: M1 Max, split 0.4 from the start;
  - sp1c: M1 Pro (`charlesrollston@charless-MacBook-Pro.local`, project copy `~/drone-ai-remote/pl3`), split 0.6, ramped.
- Seeds 61/62/63. A one-machine comparison is queued on the M1 Max and waits for sp1c's final checkpoint, which must be copied over from the M1 Pro by hand if the agent is gone.
- Remote paths are in tilt2's LOG.md. Copy checkpoints back into `tilt2/runs/<name>/`.
- Mix: old 0.5, gaps, tilt 0.2, same-gate loop 0.1, pl3 0.3, split.
- Test set: `results/split/split.pt` (512 courses, seed 2030), run with `scripts/split_eval.py`. Baseline on the M1 Pro, seeds 11/12:
  - p3d: 10.4 / 8.2% success;
  - l1z: 1.4% success.
- **Next:**
  - on ONE machine (the M1 Max), compare the three runs plus l1z and p3d on the split set, the pl3 set, the same-gate loop set and `gen_suite`;
  - pass rule:
    - ordinary courses within 2 points of l1z;
    - pl3 element rate ≥ ~88% (p3d is 92%);
    - split-S good;
  - videos with `scripts/split_media.py`, in a NEW folder, `media/split_s/`;
  - send the winning checkpoint and its course mix to the student step (item 1).

**Update 21 Dec ~01:30: split-S results (M1 Max, seeds 11/12).**
- sp1c is best:
  - split-S courses 78%, U→L element 97%;
  - pl3 element 93/95%, same-gate loop 94%;
  - old_hard 91.1/90.85 vs l1z 92.2/93.05, so 2.2 under on seed 12 and -1.65 on the two-seed mean; gen2 within.
- Decision (main):
  - give the student sp1c, or ckpt_01000/01100 if one passes strictly;
  - s2l starts from s2k's latest;
  - in parallel, consolidation sp1d from sp1c (low lr, more ordinary courses) becomes the strict-pass base of the chain.
- 01:54: sp1c ckpt_01200 was sent to the student agent (ckpt_01000/01100 fail strictly). Consolidation runs started from it, 400 iterations, ETA 03:30–04:00:
  - sp1d: M1 Max, old_share 0.65;
  - sp1e: M1 Pro, same mix.
- 01:57: s2l started on the Studio (PID 63092), from s2k ckpt_00300 with teacher sp1c. s2k was stopped at iteration 310 (STOPPED marker). Training ends ~05:10; `runs/s2l/after.sh` evaluates by ~07:00. No teacher switch mid-run.
- ~04:30: **sp1e ckpt_00400 (tilt2/runs/sp1e/) passes the chain rule strictly and is the chain base.**
  - old_hard 92.65/92.00 vs l1z 92.20/93.05; gen2 86.45/86.85; split-S 80/79%; pl3 element 96/97%; same-gate loop 94%.
  - sp1d failed.
  - a7f4 is preparing gate pairs on tilt2 (merge, baselines, sp2a command), with no launch until the owner says go.
- ~05:00: the gate-pairs step is prepared on tilt2 (9fefb34, 391 tests pass), NOT launched.
  - To launch after the owner's go: `runs/sp2a/cmd.sh` (M1 Max, pair/decoy 0.4) and `runs/sp2b/cmd.sh` (M1 Pro, 0.6), both from sp1e 400; then `runs/sp2c/cmd.sh` consolidates the better one.
  - Baselines on the pairs set: sp1e 19%, l1ag 61%.
- ~07:00: **s2l done (best = iteration 600).**
  - split-S element 58/50% (from ~1%); split-S course 5.7/2.5%; pl3 element 24–29%; family 8–9%; older sets held; gaps 4–6 points under s2j; same-gate loop 0%.
  - s2m was then asked: from s2l last with teacher sp1e 400, gap 0.25, loop 0.15, 600 iterations; plus video `media/student_split_s/`.
- 06:15: s2m started on the Studio (from s2l last, teacher sp1e 400, gap 0.25, loop 0.15). Training ends ~09:15; after.sh evaluates by ~10:15. Video `media/student_split_s/split_s_success.mp4`.
- ~10:15: **s2m done (best = iteration 400).**
  - split-S element 58/63% (levelling off); pl3 element 26/36%; two-gate 32%.
  - Gaps dropped again (24/46/43%).
  - Same-gate loop 0%: the student never comes back round.
  - Diagnostics asked for (loop video in `media/student_loop_diagnostic/`, gap failure breakdown). No s2n yet.
- ~11:30: diagnostics (commit 4ed8b40):
  - **Same-gate loop:** the student starts the loop and then abandons it. It is not perception: the counter is right 89% of the time. The loop is about 4% of training flights and longer than the 1 s horizon.
  - **Gap drop:** the students fly about 0.45 m high and hit gates' top bars. The mix is dominated by elements that climb after a gate.
  - **s2n approved:** from s2l last with teacher sp1e. Elements at most ~40% of courses, plus straight equal-height courses. loop_share 0.25, horizon 160, ×3 loss on loop legs. The no-pole gap course and the loop set go into checkpoint selection.
  - **Lesson:** students in the chain drift toward the dominant manoeuvre's habits, so keep plain courses in the mix and check height.
- 10:59: s2n started on the Studio (commit 45b2445, 404 tests). Elements on 37% of courses, level courses 16%, horizon 160, loop weight 3, --sel-extra. Training ends ~15:40; after.sh evaluates by ~17:15. At iteration 0: level no-pole 31%, drift +0.29 m, loop 0.
- ~17:15: **s2n FAILED.**
  - Height drift got worse (+0.37 to +0.61 m); level no-pole 13%; same-gate loop 2%; two-gate down to 26%.
  - Ablation approved, both arms from s2l last with sp1e, 300 iterations, with height tracking:
    - s2o (Studio): no same-gate loop;
    - s2p (M1 Max, ~/drone-ai-remote/student): no elements at all.
  - Note: s2j already drifted without same-gate loops.
- 17:05: both arms started (commit 4d0aec1):
  - s2o, Studio: ETA 18:35;
  - s2p, M1 Max: ETA 19:20. `runs/s2p/sync.sh` copies results back to runs/s2p/remote/.
  - `runs/s2o/after_both.sh` runs the joint drift comparison on the Studio, ETA ~20:15.
- ~20:15: **drift cause confirmed: the same-gate loop** (commit 1a06041).
  - Without it, s2o's height drift is +0.09 to +0.17 m; level no-pole 49%; gaps 40/67/64%, the best student so far; split-S 54%, pl3 31%.
  - s2p, with no elements, is also level but forgets the elements.
  - **s2o last is the student base.** Keep the same-gate loop out of student mixes until it has a cue (course-map input or gate marker, the owner's decision).
  - s2q was asked: continue s2o with the same mix, 600 iterations, stop if drift > +0.2 m.
- ~00:30, 22 Dec: **s2q best (iteration 500) is the best student and the student base.**
  - split-S element 63/61%, pl3 element 32/31%, two-gate 31%, long 7.2%, gen-2 8%;
  - gaps 48/70/66%, level no-pole 54%, height +0.10 to +0.13 m.
  - s2r (low-lr polish, 400 iterations) was asked next.
- 00:50: s2r started on the Studio (commit 2136917). Training ends ~02:50; evaluation by ~04:00. s2q stays the base unless s2r gains beyond noise.
- ~04:00: **s2r best (iteration 300) is the student base** (commit 2fd82ef).
  - Gaps 55/73/71% (paired gain of about 3.7 sigma over s2q); everything else within noise of s2q.
  - The Studio is idle; the next steps wait for the owner (gate pairs go-ahead, loop-cue choice).
- Gate pairs/decoys are not started; that waits for the owner's OK.
- Split-S clips: tilt2 `media/split_s/`, copy with `cp -n`.

**Earlier results awaiting the owner's decision** (nothing has been copied into `checkpoints/`; it needs the owner's OK):
- l1z + replan 20: moving tier;
- `agent-ae1c7d9cb278c47df/runs/l1ag/last.pt`: gate pairs, passes;
- `tilt2/runs/p3d/ckpt_01200.pt`: three-gate power loop, passes, 92% element rate;
- `runs/s2i/remote/best.pt`: best student.

**Other open points:**
- Owner to confirm that pl3 gate x+1 is flown backwards.
- The `pixrl` worktree is an abandoned camera-only RL attempt; ask before deleting.
- `site/` (portfolio) is not deployed and has placeholder contact details.

**Rules:**
- Copy new media into the main repo with `cp -n` only; never overwrite media.
- Commit only when asked.
- The student camera stays 96 px.
- The M1 Max on Daniels-Macbook-2022 has been returned; don't use it.

## Branches and worktrees

- `main`: the two-gate project, finished at "Final report; student plateau confirmed at 79%".
- `long-courses` (checked out): long courses (`dronerl/track.py`), `teacher_long.pt`, `media/3plus_gates`, plus the merged themed
  courses and rainbow gates (`dronerl/courses.py`, `media/courses/`, `--marks`).
- `.claude/worktrees/` holds agent worktrees (untracked in the main tree), each on branch `worktree-agent-<id>`:

| Worktree | Contents | State |
|---|---|---|
| `agent-a0be78ec7def1a8a4` | `dronerl/path.py` (shortest path through gate openings, no obstacles), `k_path` reward, `compare_paths.py`, `path_runs.sh` | p1 runs; seed-1 runs marked `done` locally ("moved to M1 Pro") until copied back |
| `agent-a973c213831c2f7c8` | themed courses + rainbow gates | merged into long-courses |
| `agent-ae212113065ec7e23` | tilted/horizontal gates, `dronerl/pilot.py` (scripted controller), power loops, tight spirals, `tilt_runs.sh` | t1a running |
| `agent-abf8d59ab7ad92b4f` | latency walk/jitter + thrust-to-weight range (`--phys`), `RelationalEncoder` (`--obst-enc rel`), gap curriculum (`dronerl/gaps.py`, `--track gap_share`), `scripts/gap_test.py`, `eval_suite.sh` | l1b done |
| `agent-a59baf81121dc9d1a` | everything in abf8 + `dronerl/refpath.py` (obstacle-aware shortest route, tested), `k_xt` cross-track reward, `mid_start`, `route_obs`, `obst_obs=0`, `graft_route.py` | gap-fix runs |
| `agent-a28e3b679957f2a59` | per-env camera FOV/tilt, `MemStudent` (frame memory 2–10 s), numbered gates, `CountStudent` (counter, pass detector, read head) | s2e on the M1 Max; s2d stopped |
| `agent-a5e3a593097417757` | RC radio live flying, demo recording, demo starts, BC regulariser | in progress |

Do not delete or reset these worktrees without asking: several have runs going or queued.

## Machines (owner's, on the local network; key auth from this Mac's `~/.ssh/id_ed25519`)

| Machine | Address | Use | Project copy |
|---|---|---|---|
| Mac Studio M4 Max, 64 GB (this one) | local | main training | this repo |
| MacBook Pro M1 Pro, 16 GB, 16-core GPU | `charlesrollston@charless-MacBook-Pro.local` | videos, evaluations, one small PPO run | `~/drone-ai-remote/{gap,path}` |
| MacBook Pro M1 Max, 64 GB, 32-core GPU (possibly someone else's laptop) | `charles@Noahs-MacBook-Pro.local` | one large run (student distillation) | `~/drone-ai-remote/student` |
| MacBook Pro M1 Max, 64 GB (loaned; **returned to its owner 20 Dec 2026 ~12:20, no longer available**) | was `charlesrollston@Daniels-Macbook-2022.local` (192.168.0.47) | none | `~/drone-ai-remote` may still be on it (left as is) |
| MacBook Pro 2015, Intel + AMD | `charlesrollston@Daniels-MacBook-Pro.local` | **not usable**: current PyTorch has no Intel-Mac builds | none |

- Set up by `git archive <branch> -- . ':(exclude)*.mp4' ':(exclude)*.gif'` piped over ssh, with uv and CPython 3.12.11 copied from this Mac
  and a venv built from requirements.txt. Change nothing on those machines outside `~/drone-ai-remote`. Use `caffeinate -is` (laptops).
- **Loaned M1 Max (`Daniels-Macbook-2022.local`):** runs there save a checkpoint every 100 iterations and keep them all, and a watcher
  on the Studio copies new checkpoints, metrics and logs back every ~15–30 min (into the run's folder in the owning worktree), so any run
  can resume on another machine if the laptop is taken back. Keep total use on it under ~1.5 GB (its disk had ~3 GB free); never fill it.
  When it's returned, delete `~/drone-ai-remote` there only if the owner asks.
- **Results are statistically, not bit-for-bit, equal across machines** (teacher_long, 512 long episodes, seed 11: 86.7% here, 86.5% on both M1s;
  different GPU generations round differently and one chaotic episode flips). Compare pilots on one machine only, and record the machine.
- Speeds: an 8192-env PPO run takes ~10.8 s/iteration on the M1 Pro; s2e distillation ~28 s/iteration on the M1 Max.

## Repository layout

```
dronerl/                package (no __init__ exports; import modules directly)
  mathutils.py          batched quaternion helpers
  physics.py            QuadParams + QuadSim: vectorised quad dynamics
  course.py             two-gate Course: random layouts, gate rules, swept collisions, obstacle observations
  track.py              Track(Course): long courses with N gates, layout bank, sliding observation window
  env.py                RaceEnv: observations, reward, termination, curriculum hooks, stats
  ppo.py                ActorCritic, RunningNorm, ObstacleEncoder, PPO
  policies.py           load_policy(path) -> callable(env, obs) for teacher or student checkpoints
  evaluate.py           unbiased one-episode-per-env evaluation, episode picking, trajectory extraction
  render.py             analytical batched ray-caster (Renderer, fpv_camera_pose), torch.compile for big batches
  student.py            Sensors (camera + IMU), Student net (CNN + GRU + aux head), StudentPolicy
  video.py              replay mp4/GIF: chase view, FPV inset, top-down map, HUD, stick display
  demos.py              demonstration .npz format, validation, CSV import, conversion to teacher observations
scripts/
  train.py              stage 1 PPO (also --long, --resume, --critic-warmup, --set overrides)
  distill.py            stage 2 DAgger distillation into the student
  evaluate.py           print metrics for any checkpoint (--long / --gates for long courses, --json)
  replay.py             record episodes, print plausibility numbers, write mp4/gif of best|median|fail
  robustness.py         success under out-of-distribution physics (latency, mass, drag, wind, gains...)
  make_long_media.py    videos + README for 3/6/12/24-gate courses (media/3plus_gates)
  record_demos.py       synthetic demos flown by a checkpoint (always tagged source="policy")
  bc.py                 behaviour cloning from a demo folder, optional critic warm-up
  after.sh              `after.sh PID cmd...`: run cmd (under caffeinate) after PID exits; used to chain jobs
tests/                  pytest suite (166 tests), CPU, independent references
checkpoints/            shipped .pt files (tracked)
results/                evaluation JSONs and robustness/drag tables (tracked)
media/                  replay videos, gifs, render stills (tracked)
runs/<name>/            per-run output: metrics.jsonl, train.log, best.pt, last.pt, src/ copy (git-ignored)
docs/DESIGN.md          conventions and module contracts
```

`runs/` names: `s1a`–`s1k`, `s1v` = stage 1 teacher runs; `s2a`–`s2c` = student; `l1a` = long courses; `bc_*` = imitation
experiments (`s1a_discarded` was launched against an unknown physics version; `s1c/exploit_example.pt` keeps the reward-hack policy).

## Conventions (must hold everywhere)

- SI units. World frame z up, ground at z = 0. Body frame FLU (x forward, y left, z up). Quaternions (w, x, y, z), body → world.
- Action `(N,4)` in [-1, 1]: `[thrust, roll rate, pitch rate, yaw rate]`. Thrust is linear in rotor-speed² between idle (-1)
  and the battery's current maximum (+1). Rates are `a * max_rate` = (12, 12, 6) rad/s. **+roll = right side down,
  +pitch = nose DOWN, +yaw = turn left.**
- Everything is batched over N envs, float32, on one `device`. No Python loops over envs.
- **MPS performance rules for hot paths** (`QuadSim.step/reset`, `Course.check`, `RaceEnv.step/observe`, the renderer): no `.item()`,
  `.cpu()`, `.tolist()`, boolean-mask indexing or `nonzero` (each forces a GPU sync). Use `torch.where` with masks. Keep op
  counts low. No float64 on MPS.
- Masked resets must leave other envs bit-identical. Tests check this for physics, course, track and env.
- State tensors in `QuadSim` are replaced, never modified in place, so references taken before `step()` stay valid snapshots.
  (A CPU bug came from an in-place update of a recorded tensor; see `evaluate.py` `live = live & ~done`.)
- Separate RNG generators for resets and steps, so resetting one env does not change the noise others see.
- Checkpoints are written to `path + ".tmp"` and then `os.replace`d.
- Tests compute expected values from closed-form physics, hand geometry or independent references (float64 RK4, numpy
  box models, brute force), never from the module under test. Keep it that way.
- Physical constants come from published sources (Sun 2022, MonoRace, NeuroBEM, Agilicious) and are commented with their
  source in `QuadParams`. Published numbers only; no code was copied. Avoid Agilicious code (restricted licence) and the TU Delft
  icra2025 branch (GPL-3.0).

## How the pieces work

### Physics (`physics.py`)
- Signal path: action → transport-delay buffer (latency 10–30 ms, resolved to substeps) → Betaflight-style rate PID with gyro and
  D-term low-pass filters, iterm-relax and clamps, running every substep → mixer (attitude before thrust, shrinks torque only past
  the full motor range) → first-order motor lag (25–39 ms) → forces.
- Integrator: 5 substeps of 2 ms per 10 ms control step, explicit midpoint with an exponential-map quaternion update. Accuracy is
  about 0.02 mm after a 0.3 s tumble against an RK4 reference, about 200× better than semi-implicit Euler at the same cost.
- Models gyroscopic rotor terms, rotor spin-up reaction, linear rotor drag scaled by rotor speed, quadratic body drag,
  Cheeseman-Bennett ground effect, a 6S battery with sag (no voltage compensation), steady wind plus OU gusts, and an IMU
  with noise and random-walk bias. `push()` applies impulsive disturbances.
- Domain randomisation is scaled by `randomize` ∈ [0, 1] per env: mass, inertia, kf, drag (±30%), motor lag, latency, battery
  resistance and charge, PID gains and wind. At 0 the vehicle is exactly nominal.
- No ground contact: touching anything is a crash, detected by the course from `sim.last_path` (substep positions).

### Course (`course.py`) and long tracks (`track.py`)
- Two-gate layout: start near x=0, gate 1 near x=8, gate 2 near x=22, arena (-4,-8,0)…(46,8,6). Opening 1.52 m (half 0.76), frame
  0.20 m wide and 0.10 m deep. Drone is a sphere of radius 0.17 m. Up to 4 cylinders and 2 boxes (ground or floating). Difficulty
  scales gate jitter and yaw (up to 30°) and the number of obstacles, which are placed greedily with clearance rules.
- `check(path, next_gate)` sweeps the whole path between steps (samples every 2 cm or closer) for crashes, with reasons
  `HIT_GATE, HIT_CYLINDER, HIT_BOX, HIT_GROUND, OUT_OF_BOUNDS, MISSED_GATE, BACKWARDS`. A **pass** needs the whole sphere inside
  the opening at the plane crossing. Crash beats pass beats miss; each physical crossing counts once. Full rules are in the module docstring.
- `obstacle_obs(pos)` gives the vector to the closest surface point plus signed clearance per obstacle slot, with a far
  sentinel for slots that are switched off.
- `Track` (a `TrackCfg` passed as `course_cfg`): 3–12 gates (up to 24 for media), turns of 10–70°, gate heights 1.2–4 m, up to 3 obstacles
  per leg, 180 m arena. Layouts are sampled leg by leg with self-clearance. Sampling is slow, so training draws from a **bank** of
  16,384 layouts that is renewed every 2,400 steps. Policies see a sliding **window** in the two-gate format: the next two gates
  and the obstacles of the current and next leg, in a leg-aligned frame where the next gate sits at x=8 (or x=22 for the finish).
  Old two-gate checkpoints therefore run on long tracks unchanged, and two-gate results are bit-identical.

### Environment (`env.py`)
- `RaceEnv(num_envs, device, cfg=EnvCfg, course_cfg=None|CourseCfg|TrackCfg, params=QuadParams, seed, auto_reset)`.
  `step(action)` returns `obs, priv, rew, done, timeout, info`.
- Observation (131 values for the two-gate course): position/10, body velocity/10, rotation matrix (9), ω/10, motor speeds/w_max,
  the last 4 actions (16), the 4 corners of the next two gates in the body frame (24), a phase one-hot (3), and obstacle features (6 slots × 10)
  plus on-flags (6). `env.raw_from` marks where the hand-scaled features begin (one-hot and obstacles); `RunningNorm` must not
  normalise them. Normalising them once stalled the curriculum. Privileged critic input adds wind, clock (or gates remaining on long
  tracks), steps since the last gate, and difficulty level.
  Some scripts hard-code column positions (`ObstacleEncoder` uses `obs[:, 38:50]` and `obs[:, 3:6]`; `bc.py` uses `MOTOR_HIST = slice(18, 38)`).
  **If you change the observation layout, update these and retrain. Every shipped checkpoint depends on it.**
- Reward: progress toward the next gate (switching to a braking term after the last gate), +10 per gate, +10 on success, -0.01 per
  step, crash/miss -20 (or 30 via `--set`) scaled up with difficulty (a quarter at 0, full at 0.3), a smoothness cost on action
  change, a body-rate cost, and a view cost `k_view` when the next gate leaves a 40° cone around the camera axis (45° uptilt).
- **Success** = every gate in order and direction, then ≥0.5 s later speed < 3 m/s and altitude > 0.5 m with no crash. Lap time = start
  to last gate. This rule exists because of a reward hack (see below). Do not loosen it.
- Curriculum: the trainer calls `set_curriculum(d)`. Resets draw level `d` with probability 0.5, otherwise uniform in [0, d].
  Only episodes at the hardest level, excluding retries, count toward stepping up. `retry_prob` re-flies failed layouts.

### Learner (`ppo.py`, `scripts/train.py`)
- PPO with GAE, value clipping, adaptive learning rate from KL (target 0.01), bootstrapping on timeouts, a bound penalty on the action mean, and
  a log-std clamp (std ≤ 0.4; clipping hides excess noise from the reward, so entropy would otherwise run away).
- Actor and critic MLPs of (512, 256, 128) with ELU. The optional `ObstacleEncoder` (`--obst-enc`) is a shared per-slot network, max- and mean-pooled,
  added to the first hidden layer through a zero-initialised map so it can be grafted onto a trained net without changing its outputs.
- `train.py` defaults: 8192 envs × horizon 48. It evaluates every 100 iterations on 1024 episodes at seed 777 and saves `best.pt`
  by score = success − 0.05 × lap. It also writes `last.pt` and `metrics.jsonl`, and copies `dronerl/` into `runs/<name>/src`.
  `--lr-decay-from`/`--final-std` anneal the learning rate and noise. That consolidation step gave the biggest late gain (89% → 96%).
  `--set k=v` overrides any `EnvCfg`/`PPOCfg` field and `--track k=v` any `TrackCfg` field. The run stops if memory goes above `--max-rss-gb`.
- Throughput on the M4 Max: about 270k env steps/s (about 125k with the obstacle encoder), about 3–5 GB.

### Student (`student.py`, `scripts/distill.py`)
- Sensors: a 96×96 image with a 100° horizontal field of view at 45° uptilt, at 50 Hz and one frame late, with randomised appearance (level 0.3). The input
  vector is gyro, accelerometer and the previous action. Nothing privileged.
- Net: a 4-layer stride-2 CNN feeds a GRUCell (hidden 256), followed by an action head and an auxiliary head that predicts gate position and normal,
  velocity, gravity and gate-1-passed.
- DAgger: the teacher's share of control fades over `--warm` iterations, and the loss is action MSE + 0.5 × auxiliary MSE over 48-step truncated BPTT.
  The default is 1024 envs, about 3.5 s per iteration and about 11–18 GB.

### Evaluation and media
- `dronerl.evaluate.evaluate()` flies exactly one episode per env (no auto-reset) at a fixed difficulty and counts all of them. Reported
  results use seeds other than training's 777 (for example 1, 2, 3, 11, 12). With 100 episodes the numbers move by several points
  between seeds, so use ≥2000 episodes when comparing.
- `video.py` renders through the same `Renderer` and encodes H.264 via `imageio-ffmpeg`. GIFs are shrunk to fit below 9.5 MB.
- `tests/test_render.py` run as a script regenerates `media/render_*`.

### Demonstrations (`demos.py`, `scripts/bc.py`)
- One `.npz` per flight at 100 Hz (format v1, documented in the module docstring). Validation catches unit, frame and sign mistakes
  (for example reversed stick axes via correlation). `from_csv` resamples arbitrary-rate logs. `to_observations` rebuilds the teacher's
  observations by replaying actions through a nominal sim, with the rigid-body state overwritten from the log.
- Status: a clone of 300 synthetic flights reaches 57–63%, and PPO fine-tuning always reduced that, with or without critic warm-up. No human log
  has been tried.

## Commands

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests                       # all tests, CPU (MPS-vs-CPU tests skip without MPS)
.venv/bin/python scripts/evaluate.py checkpoints/teacher.pt --episodes 2000 --seed 3
.venv/bin/python scripts/evaluate.py checkpoints/teacher_vision.pt --long            # or --gates 6
.venv/bin/python scripts/replay.py checkpoints/student.pt --out media/x --pick median --gif
.venv/bin/python scripts/robustness.py checkpoints/teacher.pt
.venv/bin/python scripts/train.py --name NAME --resume runs/X/best.pt --obst-enc --retry 0.5 --set gamma=0.998 r_crash=30
.venv/bin/python scripts/distill.py --name NAME --teacher checkpoints/teacher_vision.pt
nohup .venv/bin/python -u scripts/train.py ... > runs/NAME/train.log 2>&1 &         # long runs; chain with scripts/after.sh
```
Pinned deps: torch 2.15.0, numpy 2.5.5, imageio 2.38.2, imageio-ffmpeg 0.8.2, pytest 9.2.0, psutil 7.2.2, pillow 13.0.0. Python 3.12.
Run multi-word shell commands under bash, not zsh: a launch once failed on zsh word splitting.

## Lessons already learned (don't repeat them)

- **Reward hack:** success used to be counted 0.5 s after gate 2, and the policy learned to dive through in a state it could not recover from.
  Extending the window by 0.25 s took "success" from 100% to 0%. All figures from before that fix are invalid.
  `tests/test_env.py` guards against it.
- A full crash penalty from the start taught the policy to hover in front of gate 1, hence the ramp with difficulty.
- A large entropy bonus with clipped actions drove the std to its cap and gave bang-bang control, hence the std cap and higher smoothness cost.
- Normalising constant-zero obstacle features with running statistics stalled the curriculum when obstacles first appeared.
- Just after a curriculum step no episode has finished at the new level, so success must not be read as 0 there. On long tracks the trainer also waits before counting.
- Gamma 0.995 made a 0.2 s gain worth a 7% crash risk; gamma 0.998 and crash penalty 30 fixed that.
- At race speed the nose points so far down that a 20–25° camera mostly sees the floor. Use a 45° camera and a teacher trained with `k_view=0.15`.
- Launching a run before the last source save left its physics version unknown. Runs now record `git describe` and a copy of the source.
- When monitoring, watch the training PID, not the launching shell.
- Gaps between training success and eval success came from the easier training mix every time investigated, not from bugs. Verify before "fixing".
- On long courses, the 24-gate "easy" setting is not easy: the generator forces 70 deg turns on very long courses to fit the arena, and
  without obstacles the drone flies faster and clips frames (55.7% easy vs 60.5% hard). Long-course success falls roughly as the per-gate pass
  rate to the power of the number of gates; compare `s_per_gate`/`gate_pass_rate`, not lap times, across mixed lengths.
- Mean vs noisy policy: while the action std is high (~0.35–0.4) the deterministic policy can score well below the noisy one (52% vs 66% at l1a
  iteration 1300). It closed once noise and learning rate decayed. Judge on the deterministic eval, late in training.
- A student distilled with DAgger copies its teacher's habits, including bad lines: it cannot learn to thread gaps its teacher never threads.
  Distil only from a teacher that passes the gap test.
- The memory student s2d (MemStudent, horizon 100, FOV/tilt/thrust-to-weight randomisation, two teachers) trailed student.pt (45% vs ~57%
  two-gate under the same randomisation, ~3% long) after 450 iterations and was stopped. Wide thrust-to-weight (3–10) also degrades the
  teachers that label for the student (79% two-gate, 55% long), so students used 4–8 until the teachers are retrained on the wide range.
- Latency walk + jitter (10–30 ms) costs the existing teachers nothing; thrust-to-weight spread does.
- Long-course camera rendering was the student's bottleneck (462 ms vs 15 ms per 512 envs); drawing only nearby gates/obstacles cut it ~5x
  (tested equal to a full render with far objects removed). Numbered gate signs roughly double the render cost again.
- At 96 px, 100 deg FOV, gate digits are readable to ~5–7 m, unreadable at 10 m; colour carries further. Hence number + colour per gate.
- On MPS, cost tracks the number of small kernels, not FLOPs: the pooled ObstacleEncoder halves throughput mainly through separate actor
  and critic copies; changing widths barely moves the time.
- Queue scripts that wait for "no train.py running anywhere" (`after_all.sh`) can wait for hours when other agents keep launching runs.
  Chain on a specific PID instead, or start the job directly.
- Time estimates slip when the GPU is shared: each extra concurrent run stretches the others (p1 runs went from ~1 h to ~2.5 h).
- Subagents do not poll for hours. Leave a watcher (background shell waiting on the PID, locally or over ssh) and resume them when it fires.

## Working agreements for agents

- Keep LOG.md as the diary: add a dated entry (AEDT) for runs started or stopped, results, mistakes and decisions. Update REPORT.md and README.md
  when results or commands change.
- Name runs in sequence (`s1*` teacher, `s2*` student, `l1*` long courses). Never overwrite a `runs/<name>` you did not create.
  Copy a checkpoint into `checkpoints/` only after a multi-seed evaluation of 2000 or more episodes.
- Run the test suite after touching `dronerl/`. Add regression tests with independent expected values for new rules.
- The GPU is shared. Check for running jobs before launching heavy work, and keep memory well under the 44 GB `--max-rss-gb` guard (the machine has 64 GB).
- **Never overwrite or delete existing videos/GIFs in `media/`** (owner's request, 18 Dec 2026). Write new media to a new folder or new
  file names. Older versions go to `media/archive/<folder>_<run>_<when>/` (the first 3+ gate set is in `media/archive/3plus_gates_l1a_iter200`).
- **Never open visible windows** (pygame/SDL, matplotlib GUIs, video players) from tests or background jobs: the owner works at this Mac and
  pop-ups steal focus. Render off-screen (e.g. `SDL_VIDEODRIVER=dummy`); ask before anything that shows on screen.
- When stopping someone else's run, keep its checkpoints and log why in LOG.md. Mark skipped queue items with an explanatory `done` file
  rather than deleting run folders.
- Commit only when asked. Commit messages end with the co-author line used in the history.

## Requirements for future training runs (owner's request, 18 Dec 2026)

Every new teacher and student run should add some noise to **camera FOV** and **thrust-to-weight ratio**, so that the
networks do not overfit to one exact camera or airframe.

- **Thrust-to-weight:** already varied indirectly through `rand_kf` (±12%) and `rand_mass` (±10%) in `QuadParams`, which gives about 4.3–7.2
  sustained. Keep this randomisation on, and widen it toward the range of drones that will really be flown (for example 3:1 to 10:1).
  If the value is also given to the network as an input, add noise of a few percent to that input too. Then a slightly wrong measured
  value on the real drone does not throw it off.
- **Camera FOV:** currently fixed. `student.HFOV = 100` for the student; the renderer has one focal length per `Renderer`. Make the FOV
  per-env in `render.py` and randomise it per episode (for example ±10° around the nominal lens, or across the range of lenses
  that will be used). As with thrust-to-weight, if FOV is given as an input, add noise to that input as well.
- Camera tilt is a related candidate for the same treatment (fixed at 45° in `EnvCfg.cam_uptilt_deg`).
- **Latency must be random, ±10 ms, and fluctuate during the flight.** Today it is half done. `QuadParams.latency = 20 ms` with
  `latency_range = (10, 30) ms`, so each episode draws a latency in 20 ± 10 ms, but it then stays **constant for the whole
  episode**: `QuadSim.reset` sets `_delay_w` once. Future runs should also vary it while flying. Each step, move each env's latency
  with a bounded random process, for example a mean-reverting random walk plus small per-step jitter, kept within 10–30 ms. Then
  rebuild `_delay_w` from it in `QuadSim.step` (resolution is one 2 ms substep, and `_hist_len` already covers 30 ms).
  - Keep commands in order: a newer command must never be overtaken by an older one. When latency jumps down, skip ahead to the newer
    command. When it jumps up, hold the current one, as a real link would.
  - Keep `step()` free of GPU syncs (no `.item()` or masks; use `torch.where`), and add tests: the latency distribution stays within its
    bounds, its mean matches the setting, and no command is applied out of order. `test_latency_is_the_configured_number_of_ms` and
    `test_randomised_latency_distribution` in `tests/test_physics.py` are the starting points.
  - Camera latency (one 20 ms frame, `student.FRAME_EVERY`) is separate and is also a candidate for jitter.
  - Robustness so far: at a fixed 50 ms the student drops to 59%, so evaluate the new runs at 35 and 50 ms as well.
- Record the ranges used in LOG.md and in the run's command line, and evaluate both at the nominal values and across the range.
  Expect a small loss of peak performance in exchange for robustness.

### Student memory: about 1 s of continuous memory plus still frames from 2, 3, 4, 5 and 10 s ago

Today the student's CNN sees only the newest frame (20 ms old). Its GRU carries a running summary, but `scripts/distill.py` trains it
through 48-step windows only (`--horizon 48` = 0.48 s), so it reliably uses about half a second. Future student runs should have:

1. **About 1 s of trained memory.** Train with `--horizon 100` (1.0 s; it must stay a multiple of `FRAME_EVERY` = 2). This roughly doubles the
   activation memory of the training step (the student already uses 11–18 GB). If memory runs short, raise `--chunks` or lower `--envs`
   instead of shortening the horizon.
2. **Still frames from 2, 3, 4, 5 and 10 s ago** fed alongside the current frame, so the student can remember gates and obstacles it has
   flown past or that have left the view.
   - **Storage:** don't keep the whole 10 s stream (500 frames × 27.6 KB × 1024 envs ≈ 14 GB). Store one frame per second in a
     per-env ring buffer of 10 slots (≈ 280 MB at 1024 envs, uint8). Ages are then whole seconds, accurate to one camera frame. The buffer lives in
     `Sensors` (`dronerl/student.py`), is cleared on reset, and must be the same in `distill.py`, `StudentPolicy` and on the real drone.
   - **Compute:** encode each stored frame once, when it is captured, and cache its CNN feature. At run time only the newest frame goes
     through the CNN, so the per-step cost (and the Jetson timing budget) barely changes. During training, either recompute the old frames'
     features with gradients or use cached, detached features. Try detached first, since it is cheaper.
   - **Network:** give each old-frame feature its age (a learned age embedding or the age in seconds) and combine them before the GRU.
     Use a small attention or pooling layer so a missing frame can be ignored, rather than concatenating fixed slots blindly.
   - **Missing frames:** two-gate flights last only about 2–2.5 s, so frames from 3, 4, 5 and 10 s ago usually do not exist yet. Mark
     them with an explicit "missing" flag and a blank feature; never repeat the first frame as if it were old. These frames are mainly useful
     on long courses (`--long`, 3–12 gates, 5–17 s per flight). Distil on long courses too, or the network will never learn to use them.
   - **Training data:** to learn from 10-second-old frames, the rollouts must carry the ring buffer across training windows. They already
     carry the GRU state (`h0`) the same way. Do not reset the buffer at window boundaries, only at episode resets.
3. **Evaluate against today's student** on the same seeds (≥2000 episodes, two-gate and long courses). Also test separately with the old
   frames blanked, to show whether the network really uses them. Record the memory used and the per-step inference time.

### Next stage: non-vertical gates and 3D manoeuvres (owner's request, 19 Dec 2026)

Every gate is still vertical (generator 2 varies height, heading and climbs/dives only). Add 3D elements **gradually**, after the
current generator-2 runs (l1v/l1w) finish, and only once each step works:

1. **Mildly tilted gates first:** gates tilted up to ~30° (pitch and roll), on a small share of courses, with the tilt range and share
   raised by curriculum. Do not repeat t1a's mistake (branch `worktree-agent-ae212113065ec7e23`): it introduced steep tilts, horizontal
   gates and loops all at once and got 29% on its tilted mix, 0% on chimney/dive/stairwell/loop, while untilted success fell 87% → 79%.
   Reuse its geometry and pass-rule code where sound.
2. **Power loop (owner's definition, 20 Dec 2026): three gates.** The drone flies through gate x; gate x+1 stands above x and offset
   to one side, facing the opposite way, and is flown backwards near the top of the loop; gate x+2 stands beside x at the same height, on
   the same side as the offset, and is flown in the same direction as x. The loop therefore drifts sideways by one gate spacing, like a
   corkscrew. Both left- and right-hand (mirrored) versions, chosen at random. Spacings vary per element, from frames touching to about
   2–5 m apart. (The earlier "same gate twice" loop, run t2m on branch `tilt2`, is a different element; its loop-reward
   shaping may still be useful.)
   The same-gate variant lists that gate twice in its sequence, so gate numbering, the counter and the flashing "next gate" LED must handle repeats.
   The ae21 branch already has repeated-gate rules and loop-aware windows. Generator-2 gate numbers and LED glow (worktree
   `agent-acc6de1fcc22e4bfa`) are per gate slot: a repeated gate needs per-visit numbering (e.g. "3/7"), and the glow must follow the
   visit index, not the slot.
3. **Split-S:** two gates stacked vertically, one directly above the other, facing opposite ways. The drone goes through the upper gate,
   half-rolls inverted and pulls through a descending half-loop, turning around so the lower gate comes into view, then goes through
   the lower gate in the opposite direction.
4. Horizontal gates (dive or climb through) only after 1–3 work.

Rules for every step:
- Each element needs a refpath/feasibility check: the manoeuvre must be flyable within the drone's thrust and rate limits.
- Add tests with independent expected values for the pass rule through tilted and inverted openings.
- Keep a dedicated test set per element (tilted, power loop, split-S) with success, lap time and crash reasons.
- Stop if success on ordinary random courses drops more than 2 points below the starting checkpoint.
- Students: these manoeuvres point the camera at the sky or the ground. Check that the gate stays visible enough with the 45° camera.

## Known problems (open)

### Policies fly around obstacles instead of through gaps between them, even when that is much slower

**Observed (owner, 18 Dec 2026):** when two or more obstacles stand close to the racing line, the drone avoids the gap between them and
takes a wide detour around the outside, even where the gap is clearly wide enough and the detour costs a lot of time. Clear example:
`media/3plus_gates/24_gates_hard.mp4` (`checkpoints/teacher_long.pt`, a 24-gate hard course; this flight took 21.8 s against 17.1 s for the
24-gate easy one, though not all of that difference is from detours). Earlier analysis of the two-gate teacher points the same way. With obstacles on, leg 2
(gate 1 to gate 2) takes 0.89 s against 0.57 s without them, the flown path is about 11% longer than the straight line, and obstacles are
the largest single cost in lap time (about 0.31 s of 1.74 s).

**Likely causes (hypotheses, not yet tested):**
- **Detours cost almost nothing in the reward.** The progress reward is per metre closed on the next gate. It telescopes, so a longer
  path is not penalised directly, only through the time cost (`r_time` = 0.01 per step, about 1 per second) and discounting. A crash costs
  30 (× `crash_scale`). With gamma 0.998, 0.1 s is worth about 0.8 reward against about 60 for a crash, so a small extra collision risk
  in a gap outweighs a large detour. The policy is being rationally risk-averse for the reward it is given.
- **Gaps are tight for the way it is trained.** Obstacles are placed at least `min_gap` = 1.2 m apart (between bounding circles), so the
  narrowest gap leaves about 0.86 m of free width for a 0.34 m drone sphere. On top of that come wind, gusts, random pushes, latency and
  randomised mass and drag. During training, with exploration noise, a gap is genuinely riskier than open air.
- **The obstacle encoder may not "see" gaps.** `ObstacleEncoder` encodes each obstacle on its own and then max- and mean-pools them.
  A gap is a relation between two obstacles, which pooling can blur. A pairwise or attention-based encoder might represent it better.
- **Checkpoint selection favours reliability.** `score = success − 0.05 × lap` values 0.1 s at only half a point of success.
- **Long courses:** the policy sees only the obstacles of the current and next leg, so it may not plan a line through a gap whose exit
  sets up the following gate.

**How to measure it before fixing it:**
- Build fixed test layouts with two obstacles flanking the racing line at several gap widths (1.2, 1.5, 2, 3 m). The `dronerl/courses.py`
  JSON courses in worktree `agent-a973…` are a natural format. Report the share of flights that go through the gap against around it, plus
  lap time and crash rate per gap width.
- On random courses, report flown path length against the shortest path through the openings. The `dronerl/path.py` reference in worktree
  `agent-a0be…` ignores obstacles, so add an obstacle-aware version or count gap crossings directly.

**Candidate fixes (test each against a control run of equal length, ≥2000 episodes, same seeds):**
1. Path-length reward: `k_path`, already being tested as runs `p1_*` in worktree `agent-a0be…`. Check its effect on gap use specifically.
2. A gap curriculum: dedicated layouts where the fastest line goes through a gap, mixed into training at every difficulty level. A gap is
   currently random and rare.
3. A relational obstacle encoder (pairwise features or self-attention over slots), grafted with zero init like the current encoder.
4. Time pressure that does not just trade crashes for speed: lower exploration noise late in training (`min_log_std`, `--final-std`), so
   gaps are less risky to learn, and a lap-time term in checkpoint selection that is weighted more heavily.
5. Do **not** simply lower `r_crash` or raise `r_time`. That moves along the existing speed-versus-crash trade-off, and the policy would
   learn to cut corners into obstacles rather than to thread gaps cleanly.


**Findings so far (18 Dec, gap agent, worktree `agent-a59baf81121dc9d1a`; details in its LOG.md):**
- Measured on gap test courses (`scripts/gap_test.py`): teacher_long goes through 0.0% of gaps at 1.2–3 m, 0% at 5 m, 0.6% at 7 m, 22% at
  10 m; it flies to poles up to 5 m off its line and rounds their outside. It is a reflex to pass every obstacle on its far side, not a
  gap-specific risk choice. Gaps are common in training (31% of hard legs have a clear line between two obstacles), so it is not missing data.
- The choice is made 2–6 m before the gate that precedes the pair, while the pair is in the "next leg" slots. Started lined up on the pair's
  leg (or right at the previous gate's exit) it threads 100% of 2–3 m gaps, even at 14–20 m/s and ±1 m offsets. With the next leg's
  obstacles hidden it threads 92–97% but then crashes often.
- Tried and failed (each against the same start, teacher_long): relational encoder + gap curriculum (l1b), dense cross-track penalty to the
  shortest route (l1d: only tightens the detour), mid-leg starts on the route (l1e: after the decision point), starts inside the decision
  window (l1f), route points as input (l1g), route input with obstacles hidden from the actor (l1h, l1i: threads 97% but crashes ~96%,
  per-gate rate flat; plain RL does not learn precise route tracking from this graft). Fine-tuning has not moved the reflex in ~800 iterations.
- Next: a scripted route-tracking controller (adapted from `dronerl/pilot.py`) as a behaviour-cloning teacher, annealed into PPO; human RC
  flights through gaps as demo starts and a BC term (worktree `agent-a5e3a593097417757`). Retraining from the curriculum start is the fallback.
- `dronerl/refpath.py`: on random hard courses the obstacle-aware shortest route is only 0.1% longer than the straight gate-to-gate line;
  teacher_long flies a median 1.8 m from it; the 24-gate video course is 323 m shortest vs ~374 m flown.
