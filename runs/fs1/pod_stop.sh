#!/bin/bash
# Stops the Runpod pod t77fsl864yksf3 as soon as its phase-1 runs are done and copied back (saves the rest of the budget; the pod's
# own stopAt 02:20 AEDT is the hard cap). Uses the pod's own RUNPOD_API_KEY / RUNPOD_POD_ID (runpodctl inside the pod).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
PS="ssh -o BatchMode=yes -o ConnectTimeout=15 -p 24583"; PH=root@195.26.233.15
while [ ! -f runs/fs1/POD_ALL_DONE ]; do sleep 120; done
for n in fs1c fs1d fs1e; do
  rsync -az --no-owner --no-group --exclude src -e "$PS" $PH:/workspace/drone-ai/runs/$n runs/
  rsync -az -e "$PS" $PH:/workspace/drone-ai/runs/$n.log runs/$n/pod_train.log
done
echo "$(date) final copy: $(ls runs/fs1c/ckpt_01200.pt runs/fs1d/ckpt_01200.pt runs/fs1e/ckpt_01200.pt 2>&1 | tr '\n' ' ')" >> runs/fs1/pod_stop.log
$PS $PH 'export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)=" | xargs); runpodctl stop pod $RUNPOD_POD_ID' >> runs/fs1/pod_stop.log 2>&1
echo "$(date) stop requested" >> runs/fs1/pod_stop.log
