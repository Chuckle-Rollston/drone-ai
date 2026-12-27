#!/bin/bash
# s3c: long run (1500 iterations) from p1_regular on the slower camera teacher ct2a 300, after s3a exits
cd "$(dirname "$0")/.."
while [ ! -e runs/teachers/ct2a_00300.pt ]; do sleep 30; done
while pgrep -f "distill.py --name s3a " > /dev/null; do sleep 30; done
CHUNKS=10 bash runs/train_se.sh s3c runs/start/p1_regular_last.pt runs/teachers/ct2a_00300.pt 1500 5e-5 640 > runs/s3c.out 2>&1 &
sleep 30
pid=$(pgrep -f "distill.py --name s3c " | head -1)
echo "s3c pid $pid $(date)"
bash runs/after_se.sh s3c $pid > runs/s3c_after.out 2>&1
