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
