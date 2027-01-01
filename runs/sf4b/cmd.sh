#!/bin/bash
# sf4b (27 Dec 2026, M1 Max): does long training, not imitation, give the hgm line's sliding-gate skill? Continues sf4a 600 for 1200
# iterations with sf4a's mix (sliding gates 0.4, hgm ranges), motion inputs and knob/rewards, WITHOUT imitation or demo starts.
# lr 1e-4, decaying from iteration 600 (of this run) to the end; std not reset (continues sf4a's), final 0.08; critic warm-up 1 (only
# to reset the stored, decayed learning rate). Checks: runs/sf4b/watch.sh (mgate_hard every 300 iterations, stop rule at 600).
cd "$(dirname "$0")/../.."
ENVS=${ENVS:-4096} RSS=${RSS:-30} OLD=0.65 ITERS=${ITERS:-1200} DECAY=600 LRMAX=1e-4 RESET=0 FSTD=0.08 ELEM_RAMP=0 WARM=1 ML=0.15 HP=0.12 LG=0.2 PL3=0.35 BANK=${BANK:-16384} BANK_STEPS=4800 \
  EXTRA_TRACK="hg_gates=0.6 hg_max=3 hg_climb=0.35 mg_gates=0.6 mg_travel=0.5,3.0 mg_period=1.5,4.0 sample_chunk=${CHUNK:-512}" EXTRA_SET="r_gate_fast=0 r_lap_fast=0 r_time=0.01 k_near=1.5 near_clear=0.6 k_view=0.3 k_smooth=0.4 k_rate=0.001 hg_wp=1.2 hg_wp_tol=0.5 k_hg_align=15 hg_flat_fast=1 k_hg_speed=0.5 hg_vcap=7 hg_vramp=1.0 hg_brake_dist=15 hg_start=0.1 hg_start_dive=0.5 actor_motion=1 safety=1 safety_obs=4 sf_fast=0.5 sf_slow=0.01 sf_vsafe=16 ${SF_SET:-}" \
  EXTRA_ARGS="${SF_ARGS:-}" \
  exec bash runs/el/train_arm.sh ${NAME:-sf4b} ${BASE:-runs/sf4a/ckpt_00600.pt} ${SEED:-402} ${DEV:-mps} 0.2 0.25 0.2 ${MG:-0.4} 0.1
