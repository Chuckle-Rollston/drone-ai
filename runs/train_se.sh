#!/bin/bash
# student-el distillation (25 Dec 2026): CountStudent (96 px camera + IMU + gate counter) continued with DAgger from START on TEACHER
# (elements line, el2c and successors), on long courses with the elements in a minority (<= ~40 % of courses), plain/level courses kept.
#   [CHUNKS=n HORIZON=n TRACK_EXTRA="k=v ..." SET_EXTRA="k=v ..." SEL_ELEM=n EXTRA=... RSS=gb] bash runs/train_se.sh NAME START.pt TEACHER.pt [ITERS] [LR] [ENVS]
# Mix: gen-1, old_share 0.5, pl3 0.12, split-S 0.15 (with pl3 allowed), multi-loop 0.05, hairpin 0.06, loop-de-loop 0.08,
# horizontal gates 0.04 (unsolved by the teacher: small), bobbing 0.15, sliding gates 0.15, moving obstacles 0.1, longer tracks 0.15,
# gaps 0.25, mild tilt 0.2, level courses 0.15; NO same-gate loop, NO dive. Sampled shares (1024 CPU courses): any element ~33 %,
# any motion ~31 %, plain ~43 %, level ~14 %.
# Camera/airframe noise as s2x: FOV 90-110, tilt 42-48, cam noise 2/1 deg, latency walk + jitter, thrust-to-weight 4-8. Horizon 1 s.
# Selection: training mix + level no-pole success (0.25) + 256 fixed element courses (0.25 success + 0.5 gate pass rate), seed 777.
set -eu
cd "$(dirname "$0")/.."
name=${1:?run name}; start=${2:?start}; teacher=${3:?teacher}; iters=${4:-600}; lr=${5:-1e-4}; envs=${6:-768}
if [ -e "runs/$name" ]; then echo "Run $name exists; refusing overwrite"; exit 1; fi
mkdir "runs/$name"
cp -n scripts/distill.py "runs/$name/distill_source.py"
shasum -a 256 "$start" "$teacher" > "runs/$name/input_hashes.txt"
git describe --always --dirty > "runs/$name/commit.txt" 2>/dev/null || true
echo "$0 $*" > "runs/$name/cmd.txt"
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
echo "START $name $(date)"
$CAF .venv/bin/python -u scripts/distill.py --name "$name" --arch count --init "$start" --teacher "$teacher" --long --long-share 1 \
  --window --near 10 4 --leds --numbers --replan 20 --max-gates 28 \
  --track gen=1 old_share=0.5 pl3_room=1 split_room=1 mloop_room=1 hp_room=1 ldl_room=1 gates_hi=12 old_max_gates=15 gap_share=0.25 \
          leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0 \
          pl3_share=0.12 split_share=0.15 split_pl3=1 split_tries=8 dive_share=0 density_mix=0.05,0.15,0.3,0.5 mloop_share=0.05 \
          hp_share=0.06 hp_tries=6 long_share=0.15 ldl_share=0.08 hg_share=0.04 vmove_share=0.15 mg_share=0.15 move_share=0.1 level_share=0.15 ${TRACK_EXTRA:-} \
  --set bank_steps=14400 route_replan_cap=0.5 ${SET_EXTRA:-} --envs "$envs" --horizon ${HORIZON:-100} --chunks ${CHUNKS:-$((envs / 32))} --epochs 1 --iters "$iters" --lr "$lr" \
  --warm 0 --eval-every 100 --eval-episodes 256 --save-every 100 --fov 90 110 --tilt 42 48 --cam-noise 2 1 --own-from 0.8 --own-to 0.8 \
  --inject 0.05 --sel-extra --sel-elem ${SEL_ELEM:-256} --compile ${EXTRA:-} \
  --phys latency_walk=0.004 latency_jitter=0.002 tw_range=4,8 --max-rss-gb ${RSS:-40} > "runs/$name/train.log" 2>&1 || { echo "FAILED $name"; exit 1; }
grep -q "^it $iters " "runs/$name/train.log" && [ -f "runs/$name/best.pt" ] || { echo "INCOMPLETE $name"; exit 1; }
echo "TRAIN_DONE $name $(date)"
