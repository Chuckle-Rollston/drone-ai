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
```

## Human demonstrations (optional)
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
| `dronerl/demos.py` | demonstration format and import |
| `docs/DESIGN.md` | conventions and module contracts |
