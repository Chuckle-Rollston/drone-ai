#!/bin/bash
# Student step after the fs3 speed teachers (prepared 24 Dec 2026; NOT launched, waits for the owner's go).
#   bash runs/student_fast_plan/train.sh NAME START.pt TEACHER.pt PYTHON MAXMEM_GB [ITERS]
# CountStudent (camera 96 px + IMU + gate counter), continued from START with DAgger on TEACHER. Course mix: long courses only, the
# fs2/fs3 generator with pl3 + split-S on one course allowed (split_pl3, pl3_room, split_room, max 15 gates), dense obstacles as in
# the teachers' mix, gaps 0.25, mild tilts 0.2, level courses 0.15 (height drift lesson), NO same-gate loop (drift lesson) and no
# dive (the teachers' dive share is off here: not a student goal yet). Element share ~30 % of courses (<= 40 % lesson).
# Camera/airframe noise as in s2t/s2u: FOV 90-110, tilt 42-48, latency walk, thrust-to-weight 4-8. Horizon 1 s.
set -eu
cd "$(dirname "$0")/../.."
name=${1:?run name}; start=${2:?starting checkpoint}; teacher=${3:?teacher}; py=${4:?python}; maxmem=${5:?memory limit}; iters=${6:-800}
if [ -e "runs/$name" ]; then echo "Run $name exists; refusing overwrite"; exit 1; fi
mkdir "runs/$name"
cp -n scripts/distill.py "runs/$name/distill_source.py"
shasum -a 256 "$start" "$teacher" > "runs/$name/input_hashes.txt"
git describe --always --dirty > "runs/$name/commit.txt" 2>/dev/null || true
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"
echo "START $name $(date)"
$CAF "$py" -u scripts/distill.py --name "$name" --arch count --init "$start" --teacher "$teacher" --long --long-share 1 --window --near 10 4 \
  --leds --numbers --replan 10 --max-gates 15 \
  --track gen=1 old_share=0.5 pl3_room=1 split_room=1 leg_cyl=5 leg_box=2 density_mix=0.05,0.15,0.3,0.5 gap_share=0.25 \
          tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0 dive_share=0 pl3_share=0.25 split_share=0.3 split_pl3=1 split_tries=8 \
          level_share=0.15 ref_inflate=0.7 ref_inflate_min=0.35 \
  --set bank_steps=14400 --envs 768 --horizon 100 --chunks 24 --epochs 1 --iters "$iters" --lr 1e-4 --warm 0 --eval-every 100 \
  --eval-episodes 256 --save-every 50 --fov 90 110 --tilt 42 48 --cam-noise 2 1 --own-from 0.8 --own-to 0.8 --inject 0.05 --sel-extra \
  --phys latency_walk=0.004 latency_jitter=0.002 tw_range=4,8 --max-rss-gb "$maxmem" > "runs/$name/train.log" 2>&1 || { echo "FAILED $name"; exit 1; }
grep -q "^it $iters " "runs/$name/train.log" && [ -f "runs/$name/best.pt" ] || { echo "INCOMPLETE $name"; exit 1; }
echo "TRAIN_DONE $name $(date)"
