# Proposed ten-hour task: improve student distillation

Prepared 21 December 2026, approximately 08:40 AEDT. Training launch awaits the owner's choice of task. Code preparation is isolated in `.claude/worktrees/student-distill-review-20261221`, based on student commit `0143cab`. Existing s2m training and its queued evaluations have priority.

## Goal and limits

Improve autonomous completion of existing split-S, power-loop and ordinary courses while retaining earlier skills. A useful result is a tested implementation and a controlled positive or negative experimental result; improved flight performance cannot be guaranteed in ten hours.

Keep the 96-pixel camera, CountStudent architecture, teacher chain and current student lineage. Use teacher sp1e iteration 400. Do not start gate-pair/decoy training as part of this task. Do not promote anything to checkpoints or commit without the owner requesting it.

## Work and estimated budget

| Work | Budget | Completion evidence |
|---|---|---|
| Parallel code preparation and CPU tests | 45–75 minutes | Initializer remains a selection candidate; real gate-normal targets; counter embedding receives gradients; selection uses explicit training physics/config; seed and teacher-control floor are configurable. |
| Existing s2m training/evaluations | Approximately 1–2 hours from preparation time, overlaps code preparation | Trainer exits and its specific evaluation chain completes successfully. Confirm process identity and completion marker, not just absence of any Python process. |
| Two sequential continuations, 500 iterations each | Approximately 5–6 hours including selection | Both start from one immutable copy of latest completed s2m checkpoint, with same seed, code and mix. Control teacher-control floor 0; treatment 0.1. Neither starts from the other arm. |
| Held-out comparison and report/videos | Approximately 1–2 hours | Evaluate initializer/control/treatment autonomously on the same Mac and seeds, with clearly labelled physics. Report unconditional success, element reach/completion, retention and failures. |

Target approximately 8–10 hours including the current queue; timings depend on GPU contention and evaluation cost. Profile actual throughput before committing to the full budget. If the projection exceeds the remaining window, reduce both arms equally or produce a clearly labelled partial result. Save every 100 iterations; a wall-clock cutoff must leave valid checkpoints and report incomplete work honestly.

The 0.1 floor is the probability of a teacher-controlled episode during training, not a blend of action vectors. Autonomous evaluations use only the student's actions and own counter. The hypothesis is that retaining successful teacher trajectories helps the student keep exposure to maneuver states it seldom reaches alone. This is an exploratory comparison using one training seed per arm, not conclusive statistical evidence.

## Evaluation and decision

Use fresh output paths for this experiment. Baseline and both arms receive identical evaluation conditions. Existing scripts cover split-S, same-gate loops, pl3/control/family, two-gate/long/gen2 and gap widths. The historical dedicated suites use default physics; retain those comparisons and additionally label matched-training physics results separately. Never pool unlike suites into one success percentage.

- Primary outcome: held-out full-course success, particularly split-S and ordinary-course completion.
- Secondary outcomes: element completion with reach counts, gate-pass rate, crash reasons, lap time conditional on success, memory and runtime.
- Retention: flag any ordinary-course loss greater than 2 percentage points against the initializer; report evaluation uncertainty. A checkpoint that learns one element while materially forgetting older skills is not a replacement candidate.
- Preserve the initializer as a candidate even if all trained models deteriorate.
- Video deliverables: successful and typical/failed flights in a new media folder, real-time playback and actual student-camera panel; label selection and measured success rates.

Before launch, fix the initializer, teacher and dataset identities with hashes, capture full package and scripts/config/dependency versions, reserve unique run names after checking existing run folders, and verify no other GPU work was queued. The current source snapshot alone does not archive the launching script.

## Other TODOs, in priority order

1. Student reliability and retention, including same-gate loops (currently 0% for evaluated students), narrow-gap collisions and low complete-course success.
2. Evaluation fidelity: explicit physics, baseline checkpoint selection, rotation-aware maneuver checks and robust confidence reporting.
3. Prepared gate-pair/decoy teacher stage: sp2a/sp2b from sp1e, then consolidate the best candidate. Expected 7–10 hours across both idle laptops, including evaluation. Baseline sp1e is around 19% pairs-course success; earlier specialized l1ag is around 61%. This stage awaits the owner's choice.
4. Student replay/memory ablations if the simpler corrections and teacher-coverage experiment fail. Historical replay and teacher-state observability remain hypotheses, not proven root causes.
5. Drag/latency robustness, real-camera calibration, measured target-device inference and physical-model validation.
6. Horizontal gates after reliable retention of existing skills. Portfolio deployment and abandoned-worktree cleanup are separate owner decisions.
