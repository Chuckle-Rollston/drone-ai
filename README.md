# Drone gate racing with RL

A neural policy flies a simulated 5-inch FPV quad through gate 1, past obstacles and through gate 2 as fast as it can.
Simulator, learner and renderer are one small PyTorch codebase that runs on Apple GPUs (MPS); CUDA and CPU should work, CUDA is untested.

Results, reward hacks found and limits are in [REPORT.md](REPORT.md). The running diary is [LOG.md](LOG.md).

## Install
```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## Evaluate and watch
```
.venv/bin/python scripts/evaluate.py checkpoints/teacher.pt                 # 100 random episodes: success, lap time, crash rate
.venv/bin/python scripts/evaluate.py checkpoints/teacher.pt --episodes 5000 --seed 3
.venv/bin/python scripts/replay.py checkpoints/teacher.pt --out media/run --pick median --gif    # best | median | fail
.venv/bin/python scripts/robustness.py checkpoints/teacher.pt               # latency, mass, drag... beyond training
```
`evaluate.py`, `replay.py` and `robustness.py` accept teacher and student checkpoints alike.
**Success** means both gates in order and direction, then slowing below 3 m/s above 0.5 m without a crash. Lap time is start to gate 2.

## Make your own courses
```
.venv/bin/python scripts/make_courses.py                                    # slalom zigzag oval spiral hairpins stairs sprint -> media/courses
.venv/bin/python scripts/make_courses.py oval --gates 10 --leg 14 --obstacles 1 --variants 5 --out my_courses
.venv/bin/python scripts/evaluate.py checkpoints/teacher.pt --course media/courses/oval.json
.venv/bin/python scripts/replay.py checkpoints/teacher.pt --course media/courses/oval.json --out media/oval
```
A course is a small JSON file (format in `dronerl/courses.py`) plus a top view; illegal courses are refused with the reason.
Their gates run through the rainbow with circles, triangles and squares on a sign above the frame, and the finish is chequered
(`--marks` does the same on random long courses). The sign is paint only, nothing collides with it. State policies such as the teacher never see the marks;
only a camera student could learn from them, and none has been trained on them yet (`distill.py --long --marks`).

## Train
```
# from scratch: curriculum from an empty course to all obstacles and full randomisation
.venv/bin/python scripts/train.py --name my_run --iters 6000 --obst-enc --retry 0.5 --set gamma=0.998 r_crash=30
# consolidate: decay learning rate and noise (this step gave the largest gain)
.venv/bin/python scripts/train.py --name my_run2 --iters 1500 --resume runs/my_run/last.pt --lr-decay-from 1 --final-std 0.1 \
    --obst-enc --retry 0.5 --set gamma=0.998 r_crash=30 ent_coef=0
# keep the next gate in the camera view (teacher for the vision student)
.venv/bin/python scripts/train.py --name my_vis --iters 1200 --resume runs/my_run2/best.pt --lr-decay-from 200 --final-std 0.1 \
    --obst-enc --retry 0.5 --set gamma=0.998 r_crash=30 ent_coef=0 k_view=0.15
# camera + IMU student
.venv/bin/python scripts/distill.py --name my_student --teacher runs/my_vis/best.pt
```
The shipped teacher came from a chain of resumed runs (LOG.md), not from exactly these commands; the first command as written has not been run end to end.
Each run writes `metrics.jsonl`, `best.pt`, `last.pt` and a copy of its source to `runs/<name>/`. Start long runs with `nohup ... &`.

Options added for the long-course teacher (all off by default, so older runs and results are unchanged):
```
--phys latency_walk=0.004 latency_jitter=0.002 tw_range=3,10   # latency moving within 10-30 ms in flight; thrust-to-weight 3:1 to 10:1
--track gap_share=0.15                                         # gap curriculum: cylinder pairs on the racing line in 15% of courses
--obst-enc rel                                                 # relational obstacle encoder (attention over obstacle pairs)
--lap-weight 0.1 --gap-eval 256                                # checkpoint score weights lap time more; log the gap test at each eval
# swap a checkpoint's pooled obstacle encoders for the relational one before fine-tuning it with --obst-enc rel
.venv/bin/python scripts/fold_encoder.py checkpoints/teacher_long.pt runs/x_fold/folded.pt --long --track gap_share=0.15 --phys ...
# through the gap or around it? fixed test courses with 1.2-3 m gaps (media/courses/gaps)
.venv/bin/python scripts/gap_test.py checkpoints/teacher_long.pt --episodes 2000 --seed 11
# shortest path through obstacles (REPORT.md): graft a route input, imitate the scripted route tracker, then plain RL
.venv/bin/python scripts/graft_route.py checkpoints/teacher_long.pt runs/X/graft.pt --points 6 --step 2.5
.venv/bin/python scripts/train.py --name X --long --resume runs/X/graft.pt --obst-enc --bc-coef 3 --bc-iters 600 --bc-tracker --bc-gate 1 \
    --track gap_share=0.3 ref_inflate=0.5 --set route_obs=6 route_step=2.5 k_xt=0.05 xt_free=0.75 mid_start=0.2 ...   # see LOG.md, run l1k
.venv/bin/python scripts/gap_usage.py runs/X/best.pt --episodes 2000 --seed 11      # gaps flown through, flown / shortest route
scripts/eval_suite_long.sh runs/X/best.pt TAG                                        # the 2000-episode comparison in results/shortest_path
```

### Safety knob (0 = race, speed over everything; 1 = safest)
One extra input in [0, 1], set per flight, so the same network can race (0) or fly a cautious deployment mode (1). It is grafted onto an
existing teacher with a zero-initialised input column (identical behaviour at load), then fine-tuned with rewards that depend on it
(`EnvCfg.safety`, `sf_*` fields in `dronerl/env.py`; LOG.md 26-27 Dec 2026). The camera student gets the same input (branch
`safety-student`, `distill.py --knob`).
```
# fine-tune a knob teacher from any long-course teacher (see runs/sf1c/cmd.sh for the full course mix)
.venv/bin/python scripts/train.py --name sf --long --resume TEACHER.pt --obst-enc --critic-warmup 20 ... \
    --set safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16 ...
# fly any checkpoint at fixed knob values (a checkpoint without the knob flies once; --graft flies it grafted at every s)
.venv/bin/python scripts/safety_sweep.py runs/sf/ckpt_00600.pt --s 0 0.25 0.5 0.75 1 --sets old_hard gen2 everything2 level --seeds 11 12
.venv/bin/python scripts/safety_table.py results/safety/sweep.jsonl
# the same courses at s = 0 (left) and s = 1 (right)
.venv/bin/python scripts/safety_media.py --ckpt runs/sf/ckpt_00600.pt --tag sf --out media/safety_knob_sf_DATE
```
In code: `teacher_policy(path, device, safety=0.8)` or `student_policy(path, device, safety=0.8)`; at run time `env.set_safety(s)`.

## Human demonstrations (optional)

## Fly it yourself with your radio
Fly the simulated quad live with an RC radio, in an FPV window. Every flight is recorded, so training can learn from it (mostly the lines
through gaps between obstacles, which the RL pilot never finds by itself).

**One-time setup** (a separate venv, so the training venv stays unchanged):
```
uv venv --python 3.12 .venv-fly && uv pip install --python .venv-fly/bin/python -r requirements.txt -r requirements-fly.txt
```
**Connect the radio** (Jumper T-Lite, EdgeTX): select the model you fly your quad with, plug the radio into the Mac by USB-C, and pick
**"USB Joystick (HID)"** in the menu the radio shows (not "USB Storage" and not "USB Serial"). The Mac lists it as "Jumper TLite Joystick";
no driver is needed. Each stick and switch must be on its own channel in that model's mixer (AETR or TAER both work), and the arm switch
must be on an AUX channel (usually channel 5). Its ELRS module keeps transmitting while plugged in, so keep your real quad unpowered.

**Calibrate once** (terminal, no window; it asks you to move each stick and flip the arm switch, then saves `flights/radio.json`):
```
.venv-fly/bin/python scripts/calibrate_radio.py --rates 1.0,0.70,0.0 1.0,0.70,0.0 1.0,0.70,0.0
```
`--rates` are your Betaflight rates per axis (RC rate, super rate, expo; these numbers are Betaflight's defaults). With
`--rate-type actual` give center, max rate and expo instead (e.g. `70,670,0`). The simulated quad rotates at most 688 deg/s in
roll and pitch and 344 deg/s in yaw; faster rates are clipped, and the script tells you from how much stick.

**Fly** (one line):
```
.venv-fly/bin/python scripts/fly.py --course gaps
```
`--course hard24` is the 24-gate hard course from media/3plus_gates, `--course random --gates 12 --seed 7` random ones,
`--course path/to/course.json` any course file. Flip the arm switch with the throttle down, then raise the throttle to take off.

**Dives:** `--course dive-practice` is a short hand-made course (gate, the five-gate dive with its flat gates 2 m apart, one exit
gate; no obstacles; `--dive-spacing 0.6` for the tightest). `--course dive` flies the 512 courses of the dive test set
(results/dive/dive.pt), each started 17 m before the dive (`--dive-lead`), N/B = next/previous course. Kept flights go to
`flights/dive_practice_<spacing>m/` and `flights/dive/dive_cNNN/`; `scripts/dive_flights.py` summarises them (runs/dvh_plan.md:
how they would be used to train the teachers).

After the last gate the screen says **LAST GATE - BRAKE**: a flight only counts as a success once, at least 0.5 s after the last
gate, the quad is below 3 m/s and above 0.5 m. Flying on at speed into the ceiling or the ground is a crash.

When a flight ends (success, crash, miss, timeout) the picture freezes and asks what to do with it:

| | Radio (default, no setup) | Keyboard | Radio switch (optional) |
|---|---|---|---|
| keep the flight | roll stick RIGHT, held 0.4 s | Enter or S | `keep` |
| discard it | roll stick LEFT, held 0.4 s | Backspace or D | `discard` |
| rewind and fly on | pitch stick BACK, held 0.4 s | Z or Left arrow (also during a flight) | `rewind` (also during a flight) |
| take the default and restart | disarm | R | `reset` |

The sticks must first come back to centre after a crash, so a crash with full deflection decides nothing. The default is: successes
are kept, everything else is discarded. Only kept flights are written (each file appears whole); discarded ones leave no file
(`--keep-discards` puts them in `flights/_discarded/` instead). A **rewind** puts the quad back into the exact recorded state of
`--rewind` seconds earlier (default 2), drops what came after, freezes for `--countdown` seconds (default 1) and continues, so you
can retry a gap; the saved flight stays one continuous trajectory that replays exactly, and its info counts the rewinds.
Optional switches: in the model's MIXES page put a spare switch on its own channel (e.g. a 3-position switch on CH6: up = keep,
down = discard; a 2-position one on CH7 = rewind), then run `calibrate_radio.py` and flip them when it asks.

Other keys: Space pause, N / B next / previous course, 1 / 2 / 3 speed 100 / 50 / 25 % (between flights), M map, H help, Esc quit.
`--fov 110 --uptilt 30` set the camera. The quad is the nominal one with no wind; `--randomize 1` gives the training randomisation
(heavier or lighter, wind, gusts, pushes). The first start takes about 45 s to prepare the picture, later ones a few seconds.

Kept flights go to `flights/<course>/<time>_<outcome>.npz` (format v2, `dronerl/flights.py`). Training reads every subfolder of
`flights/` except those starting with `_`. A flight that passed every gate and then crashed can be cut at its last gate instead of
thrown away: `.venv-fly/bin/python scripts/trim_flight.py FILE --move-original` writes `FILE_trimmed.npz` (outcome "trimmed") and
moves the original to `flights/_discarded/`.

**What helps training most:** 30 to 100 flights, most of them through the gaps: the gap courses (`--course gaps`: 32 courses with
gaps of 1.2 to 3 m and 8 without obstacles; press N for the next) and the 24-gate hard course. Crashes are useful too (the states before them are kept);
finished flights more so. Full speed is best; slow-motion flights are marked as such.

**Train with them** (on top of a trained teacher):
```
.venv/bin/python scripts/train.py --name l1_demo --long --resume checkpoints/teacher_long.pt --obst-enc --start-difficulty 1 \
    --demos flights --demo-starts 0.2 --bc-coef 0.1 --bc-iters 300 --retry 0.5 --set gamma=0.998 r_crash=30 k_view=0.15
```
`--demo-starts 0.2` starts a fifth of the training episodes in recorded states, on the recorded course, weighted towards the 1.5 s
before a gap (`--demo-gap-weight`). `--bc-coef` adds a loss that pulls the policy towards your commands in your states, fading to 0
over `--bc-iters` iterations. Neither has been tried with real flights yet.

## Human demonstrations from logs (optional)
```
.venv/bin/python -m dronerl.demos flight.csv course.json out.npz --source human   # format documented in dronerl/demos.py
.venv/bin/python scripts/bc.py demos_folder --name bc1
.venv/bin/python scripts/train.py --name bc1_rl --resume runs/bc1/bc.pt --critic-warmup 30
```
Warning: in every test so far the last step made the clone worse, with or without the critic warm-up. See REPORT.md.

## Layout
| Path | What |
|---|---|
| `dronerl/physics.py` | vectorised quad dynamics, motors, battery, rate controller, latency, IMU, wind |
| `dronerl/course.py` | random layouts, strict gate checks, swept collisions |
| `dronerl/track.py`, `courses.py` | courses with 3+ gates: random ones, and shapes, rule check and files |
| `dronerl/env.py` | observations, rewards, episodes, curriculum hooks |
| `dronerl/ppo.py` | PPO, asymmetric critic, obstacle encoder |
| `dronerl/render.py`, `video.py` | batched ray-cast camera, replay videos |
| `dronerl/student.py` | camera + IMU student |
| `dronerl/radio.py`, `live.py`, `fpv.py`, `flights.py` | radio mapping and rates, live flying, FPV drawing process, recorded flights (v2) |
| `dronerl/demostarts.py` | training resets into recorded states, gap detection |
| `dronerl/demos.py` | demonstration format and import |
| `docs/DESIGN.md` | conventions and module contracts |
