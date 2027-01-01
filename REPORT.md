# Report: RL drone gate racing in simulation

18 December 2026. Diary with every run and mistake: [LOG.md](LOG.md). Commands: [README.md](README.md).

## Result
A neural policy flies a simulated 0.75 kg, 5-inch quad through gate 1, past up to six obstacles and through gate 2, on randomised layouts.
Tests used fresh random layouts at full difficulty, with all physics randomisation on.

| Policy | Sees | Success | Crash | Average lap | Best lap | Episodes |
|---|---|---|---|---|---|---|
| `checkpoints/teacher.pt` | exact state, obstacle positions | **96.0%** | 4.0% | 1.73 s | 1.25 s | 10,000 |
| `checkpoints/teacher_vision.pt` | same; trained to keep the gate in view | **96.0%** | 4.0% | 1.74 s | | 5,000 |
| `checkpoints/student.pt` | 96 px camera, gyro, accelerometer, own past actions | **78.6%** | 21.2% | 1.72 s | 1.28 s | 4,000 |

The requested 100-episode evaluation (seed 1) gives 98 / 98 / 82% for the three. With 100 episodes these move by several points between seeds, so use the table.

- **Success** means both gates in order and in the right direction, then slowing below 3 m/s above 0.5 m without a crash.
- **Lap time** is from the start to gate 2, over successful episodes. Top speeds reach 29 m/s.
- **Videos:** `media/teacher_best.mp4`, `media/student_best.mp4` (also `.gif`), `media/student_median.mp4`, `media/student_fail.mp4`.

## Long courses (3 or more gates)
Branch `long-courses`. Random courses of 3–12 gates, turns of 10–70°, gates 1.2–4 m high, about three obstacles per leg, full randomisation.
The policy sees the next two gates and the obstacles of the current and next leg in the original observation format, so every
two-gate checkpoint runs on these courses unchanged.

`checkpoints/teacher_long.pt` is `teacher_vision.pt` fine-tuned for 2,500 PPO iterations (run l1a, about 2.3 h). Without that fine-tune, `teacher_vision.pt` manages 2%.

| Courses (full difficulty) | Success | Gates passed | Time per gate | Episodes |
|---|---|---|---|---|
| random 3–12 gates | **86.9%** | 98.1% | 0.88 s | 4,000 (seeds 11, 12) |
| 3 gates | 94–98% | | | (part of the above) |
| 6 gates | 91% | | | |
| 12 gates | 75–79% | | | |
| exactly 12 gates | 79.7% | 98.1% | 0.90 s | 1,000 |
| exactly 12 gates, no obstacles or randomisation | 100% | | | 1,000 |
| exactly 24 gates (twice the training maximum) | 60.5% | 97.9% | 0.93 s | 1,000 |

Failures are crashes, mostly into gate frames; there are no timeouts. Success falls with length roughly as the per-gate pass rate to the power of the number of gates.
On 24-gate courses the easier setting scores lower (55.7%). To fit that many gates in the arena, the generator forces 70° turns everywhere, and without obstacles the drone flies faster (0.71 s per gate).
Videos: `media/3plus_gates/`.

On seven hand-designed courses (`media/courses/`, 500 episodes each): sprint (8 gates) 93%, hairpins (14) 90%, zigzag (12) 86%, slalom (10) 82%, stairs (9) 79%, spiral (18) 77%, oval (14) 69%.

## Shortest path through obstacles (runs l1d-l1p)
`teacher_long` never flies between two obstacles, even through a 3 m gap: 0.2% of gap pairs on random courses, and 0% on the gap
test courses. It flies 14.6% further than the obstacle-aware shortest route (`dronerl/refpath.py`: a visibility graph over inflated
obstacles, tested against a grid Dijkstra). The cause is a learned habit, not a missing input. Started on the route just before a
pair, the policy goes through 100% of the time. From normal starts the decision is made 2-6 m before the previous gate, and it always
chooses to go round. Reward shaping (a cross-track term), mid-route starts, a route input alone and human demo starts (11 flights on
one course) did not change that.

What worked: a route input grafted onto `teacher_long` (zero-initialised, opt-in `route_obs`), plus behaviour cloning on visited states
toward a scripted route tracker (`dronerl/tracker.py`, `--bc-tracker`, weight 3 fading out over 600 iterations, run l1k). That was
followed by 1,500 iterations of plain RL (l1o). Results are 2,000 episodes at seeds 11 and 12, full difficulty (`results/shortest_path/`):

| | teacher_long | l1o (best) |
|---|---|---|
| success, random 3-12 gates | 87.7 / 86.0% | 79.9 / 79.8% |
| time per gate | 0.88 s | 0.89 s |
| flown length / shortest route | 1.146 | 1.027 |
| gap pairs flown through | 0.2% | 81% (89% of gaps under 1.5 m, 65% over 6 m) |
| gap test, 1.2-3 m: through, success, lap | 0%, ~97%, 4.5-4.9 s | 100%, 98.7-99.8%, 4.2-4.3 s |
| 24 gates | 60.5% | 44.9% |

The new policy takes the shortest route at the same speed, but hits obstacles more often (319 against 121 obstacle crashes per 2,000).
It is not yet a replacement for `teacher_long`. Videos are in `media/shortest_path/`.

## What works
- **Full pipeline on the Mac:** physics, course, camera, learner, evaluation and replay all run on the M4 Max GPU. The teacher trains at about 270,000 steps per second (125,000 with the obstacle encoder). Memory stayed below about 18 GB.
- **Teacher robustness:** success stays above 90% with 50 ms latency, 50 ms motor lag, 15% extra mass, 15% more or less thrust, or 30% weaker rate control.
- **Camera-only flight:** the student gets no position, velocity or map. It reaches 93.9% at half difficulty (1,000 episodes).
- **Tests:** 155 automated tests cover physics, course, renderer, environment and demonstrations.

## What doesn't work yet
- **The student crashes in about one flight in five.** Roughly half its failures are gate-frame hits, the rest mostly obstacles. It has levelled off: another 1,200 iterations gave 79.1% against 78.6% on the same 4,000 layouts, within chance, so I kept the earlier checkpoint.
- **Both policies rely on the drag model**, the student heavily:

| Change (not seen in training) | Teacher | Student |
|---|---|---|
| none | 96–97% | 78–79% |
| half the drag | 87% | 45% |
| double the drag | 84% | 42% |
| double the wind | 90% | 57% |
| 50 ms latency | 91% | 59% |
| mass +30% | 86% | 63% |

  1,000 episodes per cell for "half the drag", 2,000 for the others.

- **Fine-tuning from demonstrations makes things worse.** Cloning 300 synthetic flights gives 57–63%. Every PPO fine-tune then reduced it, ending at 4–33%. I suspected an untrained critic, but training the critic first did not help (final 27% and 7%). Small batches may be part of it: these were short CPU runs, and the RL-trained teacher also lost ground in the same setup. The cause is not established. No human flight log has been tried.
- **The last 4% of teacher failures** cluster on particular layouts. I did not establish whether some of those are impossible to fly.
- **Nothing has been tested on real hardware or against real flight data.** CUDA is also untested.
- **Reproducibility:** the teacher came from a chain of resumed runs with fixes in between. The from-scratch command in the README has not been run end to end.

## Physics engine
Written for this project in PyTorch (`dronerl/physics.py`); thousands of drones are simulated at once.

- **Motion:** full 3D rigid body with gyroscopic terms, 2 ms steps. Position error is about 0.02 mm after a 0.3 s tumble, against a much finer reference.
- **Motors:** 30 ms lag, idle limit and saturation, sustained thrust 6 times weight, battery sag.
- **Control:** the policy commands thrust and body rates at 100 Hz. A Betaflight-style rate controller with filters runs underneath, with 10–30 ms of delay.
- **Air:** body and rotor drag, ground effect, wind and gusts.
- **Sensors:** gyro and accelerometer with noise and drifting bias. The camera runs at 50 Hz, one frame late.
- **Randomised every episode:** mass, inertia, thrust, drag, motor lag, latency, battery, controller gains, wind, random pushes, gates, obstacles and start.
- **Collisions:** checked along the whole path between steps, using a 17 cm sphere for the drone. Gate passes need the full drone radius inside the opening.

Airframe constants come from published 5-inch quads (Sun 2022, MonoRace, NeuroBEM, Agilicious). I used published numbers only, and copied no code.

**Known limits**
- **Drag along the rotor axis is partly assumed**, and it matters. The policies brake with it after gate 2, with peaks of 10–12 g.
- Battery, wind and sensor-noise levels are assumptions. Rotor inertia is inferred and could be about 4 times too low.
- Not modelled: turbulence from the drone's own propellers, off-centre mass, differences between motors, and contact (any touch ends the episode).
- Throttle is at its limit for about 85% of the teacher's flight. That is expected when flying for time, but it leaves little margin and would heat real motors.
- The camera image is simple: no motion blur, lens distortion, obstacle shadows or realistic textures.

## Reward hacks and training problems
**Reward hack: "success" followed by a crash.** Success was first counted 0.5 s after gate 2. The policy learned to dive through in a state it could not recover from. Extending the check by 0.25 s took 100% success to 0%. Success now requires a controlled slow-down, with a braking reward and regression tests. All results here use the new rule.

| Other problem | Fix |
|---|---|
| Hovered in front of gate 1, because crashing cost more than waiting | Crash penalty grows with difficulty |
| Control slammed between limits, with exploration noise at its cap | Noise cap, smaller entropy bonus, higher smoothness cost |
| Noisy flight could cost more than crashing (found in review, never seen in training) | Rebalanced penalties |
| Training stalled when obstacles first appeared | Obstacle inputs no longer normalised by running statistics |
| Took risks for small time gains | Longer reward horizon, larger crash penalty |

I viewed frames from best, median and failed replays. Flight looked physical, with no clipping through objects.

## Key decisions
1. **Own simulator, not Isaac.** Isaac needs an NVIDIA GPU.
2. **Two stages.** A teacher learns with perfect information, then a camera student copies it.
3. **A separate teacher for the camera.** At race speed the drone pitches so far forward that the first teacher had the gate in view only 71% of the time, even with a 45° camera tilt. Adding a view cost raised that to 92% with no loss in success or speed.
4. **Finish with low learning rate and noise.** This gave the largest late gain, from 89% to 96%.

## Next steps toward hardware
1. **Measure your drone:** mass, thrust curve, motor lag, end-to-end latency and especially drag. Put these in `QuadParams`.
2. **Widen drag randomisation** (currently ±30%) and retrain both stages. This is the clearest weakness found.
3. **Improve the student:** more of the same training no longer helps. Try RL fine-tuning from the camera, higher resolution or a longer memory. Copying alone cannot teach it to slow down when it is unsure.
4. **Close the image gap:** use your camera's calibration, add blur, exposure changes and real textures, or feed the student a gate detector's output.
5. **Time the student on the Jetson.** It has not been run there; it must hold 100 Hz within the latency budget.
6. **Build up slowly:** replay real logs through the simulator, test with the real flight controller in the loop, then fly with a thrust limit, a soft gate, a net and a kill switch.
