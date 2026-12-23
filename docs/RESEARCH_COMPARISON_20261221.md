# Drone AI research comparison — 21 December 2026

The project follows established privileged-teacher / sensorimotor-student research. Its most consequential gaps are observability, evaluation consistency, continual-learning retention and physical validation. More training alone does not establish that those gaps are resolved.

This review inspected the actual s2j and sp1a–c launch configurations, saved package sources and evaluation implementations, then checked overnight handoffs through s2m/sp1e. No running experiment was changed. Progress figures are snapshots, not final results for s2m.

## Versions and structure

| Component | Verified version and implementation | Interpretation |
|---|---|---|
| Main checkout | Initially b1cd0a0, long-courses; live work is in separate worktrees | Main README/checkpoints do not describe every active experiment. |
| Split teachers sp1a–c | Saved remote package hashes match tilt2 5a088530; core training/element code matches 1fdcf73 | PPO privileged-state control, not camera-policy learning. Remote archive logs contain no Git identifier; scripts were not saved in run src. Present-day hashes support provenance but cannot prove launch-time script contents. |
| Student s2j | Launch b389e90, reviewed HEAD 16d4d2e with no intervening code change; saved package matches | CountStudent: 96px RGB, IMU, previous action, lens calibration beliefs, counter and course-length metadata; CNN + GRU + attention over old frames. |
| Overnight continuation | sp1c → consolidation sp1e; s2j → s2k → s2l → s2m, current student worktree HEAD 0143cab | Initial audit findings apply to the inspected s2j version. Re-audit newer code before assuming each defect persists. |

The package separates physics, course geometry, environment/reward, PPO, rendering, student sensing/network and evaluation. This is a sensible experimental structure. Worktrees and remote copies require a manifest connecting checkpoint hash, full source, config, datasets and dependencies; saving only dronerl is insufficient for complete reproduction.

## Comparison with primary research

| Research | Relationship to this project | Practical implication |
|---|---|---|
| [Deep Drone Acrobatics, Kaufmann et al., RSS 2020](https://rpg.ifi.uzh.ch/docs/RSS20_Kaufmann.pdf) | Privileged optimal-control demonstrations train a sensorimotor acrobatics policy, with visual abstractions and physical deployment. Your teacher is learned using PPO and your student uses rendered RGB and memory. | This is a close precedent for the learning architecture and maneuvers. Teacher skill does not establish student skill or transfer to real camera observations. |
| [Learning High-Speed Flight in the Wild, Loquercio et al., 2021](https://arxiv.org/abs/2110.05113) | Privileged imitation maps noisy sensing to collision-free trajectories in a receding-horizon system. Your student directly emits thrust/rate commands. | Useful evidence for privileged learning, but output abstraction and task differ. Compare trajectory-level supervision as a separate experiment rather than comparing headline success percentages. |
| [Swift, Kaufmann et al., Nature 2023](https://www.nature.com/articles/s41586-023-06419-4) | Learned racing control outputs thrust/body rates, supported by explicit perception/state estimation and empirical real-data models. | Your control interface is related; raw-pixel distillation and assumed simulator parameters are substantially different. Swift's real-system calibration is a more relevant comparison than simulator top speed. |
| [Demonstrating Agile Flight from Pixels without State Estimation, Geles et al., RSS 2024](https://arxiv.org/abs/2406.12505) | Asymmetric actor–critic training uses a task-relevant gate-edge representation, supplied by a detector at deployment. | A gate-mask/edge student is a useful controlled baseline for whether raw RGB perception is limiting learning. The representation and physical deployment distinguish it from this project. |
| [Dream to Fly, Romero et al., 2025 preprint / 2026 revision](https://arxiv.org/html/2501.14377v2) | DreamerV3 learns a world model and pixel policy without a privileged teacher. | An alternative research direction, not an established fix for the present student. The revised paper reports hardware-in-loop physical dynamics with rendered images, and about 240 hours to converge; it does not establish real-camera transfer. |
| [MonoRace, Bahnam et al., 2026 preprint](https://arxiv.org/html/2601.15222v1) | Monocular perception plus model-based state estimation; small neural control directly commands motors at 500Hz. | Your 100Hz thrust/rate policy with an inner PID is a different control level. Compare sensing robustness, calibration and end-to-end latency, not raw frequency or speed in isolation. |
| [Learning to Fly in Seconds, Eschmann et al., 2023/24](https://arxiv.org/abs/2311.13081) | Asymmetric RL, curriculum and optimized simulation with direct RPM control and physical validation. | Its short training time concerns a different task/control setup. It cannot predict the cost of learning visually guided multi-gate acrobatics here. |
| [DAgger, Ross et al., AISTATS 2011](https://proceedings.mlr.press/v15/ross11a/) | Addresses the distribution shift caused by a learner's own actions, aggregating teacher-labelled visited states. | s2j collects teacher labels on learner-visited states but discards each rollout window after training. Describe it as online imitation with DAgger-style collection; the original aggregate-dataset guarantees do not transfer automatically. |
| [Distilling the Knowledge in a Neural Network, Hinton et al., 2015](https://arxiv.org/abs/1503.02531) and [Policy Distillation, Rusu et al., 2015/16](https://arxiv.org/abs/1511.06295) | Knowledge/policy transfer is the general family. Your implementation regresses continuous teacher actions, with auxiliary supervision and unequal teacher/student observations. | Temperature-softened classification targets are not a direct recipe for this continuous-control problem. Measure teacher/student information gap and closed-loop outcomes; compression is not established without size/runtime measurements. |
| [CLEAR, Rolnick et al., NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) | Uses replay and behavioral cloning to reduce forgetting during sequential learning. Your teacher chain resamples previous course types. | Task mixing is a retention strategy but is not historical replay. Test a bounded replay buffer for student imitation and retention across every earlier skill. Do not add off-policy data to PPO without appropriate algorithmic treatment. |
| [Deep RL at the Edge of the Statistical Precipice, Agarwal et al., NeurIPS 2021](https://arxiv.org/abs/2108.13264) | Explains uncertainty when few training runs are evaluated. | sp1a/b/c change seeds along with curriculum/share. Their results select candidates, but one run per setting cannot identify a causal curriculum effect. Repeating evaluation seeds on fixed geometry is not repeating training seeds. |

## Findings that affect interpretation

1. **Selection baseline:** inspected s2j `scripts/distill.py:231,293` starts best at -1e9 and excludes iteration-zero evaluation from updates. Thus a checkpoint worse than initialization can be called best. Compare the initializer explicitly. This is confirmed code behavior, not an explanation of all student failures.
2. **Physics mismatch:** s2j selection evaluation and the dedicated split/pl3 evaluators omit physics overrides. Default domain randomization remains enabled, but latency walk/jitter and the student's explicit wide thrust-to-weight setting are omitted. Report nominal, matched-training and out-of-distribution suites separately.
3. **Metric meaning:** `split_eval.py:75` and `pl3_eval.py:130` measure ordered gate traversal conditional on reaching the element. They do not check inversion/rotation history. Report reach count, conditional element completion, unconditional course success and an independent attitude/trajectory maneuver check together.
4. **Geometry tests:** hand-built paths validate pass rules, not closed-loop dynamic feasibility. The feasibility bound is an idealized check. Unit-test success and physically executed maneuver success are distinct evidence.
5. **Student targets:** inspected `student.py:295` uses a yaw-only gate-normal auxiliary target despite pitched gates. Counter embeddings are prepared under no_grad in rollout, so that embedding receives no gradient through the stored input. Both deserve targeted checks before another expensive experiment.
6. **Partial observation:** teacher state includes geometry and route information unavailable directly to the student. A one-second gradient horizon is not a proven one-second memory limit, nor proof of ten-second recall from stored features. Test memory blanking, obscured gates, counter errors and recovery behavior.
7. **Visual protocol:** simulation supplies course length, true-progress-driven LED cues and windowed scene selection. Establish which cues physically exist and test full-scene rendering equivalence. These are potential observation-protocol differences; leakage or a causal performance effect has not been established.
8. **Reality gap:** numerical integration checks do not validate assumed aerodynamics. Existing REPORT.md documents strong drag sensitivity, simplified imagery and no physical validation. Real data, camera calibration and measured latency remain necessary evidence for deployment claims.

## Overnight results and videos

The 21 December handoff reports sp1e iteration 400 at 79.3–80.3% full-course split-set success and 96.3–97.2% conditional upper-to-lower traversal. Ordinary-course results meet the repository's retention rule. s2l reaches 50.0–57.9% conditional split-element completion, but only 2.5–5.7% full-course success on seeds 11/12. These figures expose the gap between acquiring part of a maneuver and completing the full course.

At 08:23–08:25 AEDT, s2m remains active around iteration 400/600. Its iteration-400 selection evaluation is 1.6% on 256 mixed courses; this is not the dedicated split-S suite and cannot be compared directly with the preceding split-set percentages. The original sp1a–c comparison completed; the missing sp1c checkpoint was transferred by other ongoing work.

Existing main-repository videos, each documented by its adjacent README:

- `media/student_split_s/split_s_success.mp4`: s2l iteration 600, median-time successful flight, real time; actual student camera panel. Recording-specific full-course rate 6.1% with LEDs always on.
- `media/student_powerloop/power_loop_success.mp4`: s2j iteration 500, median-time successful family-course flight, real time; actual student camera panel. Recording-specific full-course rate 5.9% with LEDs always on.
- `media/split_s/sp1c_touch_exitright_ok_course31_gates4-5_0.65s.mp4`: teacher sp1c, selected successful split-S segment, real time.
- `media/power_loops_3gate/p3d_touch_left_ok_course5_gates4-6_0.91s.mp4`: teacher p3d, selected successful power-loop segment.

These clips demonstrate selected simulated behaviors. They are not representative samples of full-course reliability, and teacher clips use earlier teachers than the currently distilled sp1e.

Recommended next order: verify selection/domain/target issues; evaluate all retained skills using fixed held-out geometry and multiple training seeds; add rotation-aware maneuver metrics; compare student replay and perceptual-abstraction baselines; then assess physical-model and real-camera transfer. No new training was launched for this review.
