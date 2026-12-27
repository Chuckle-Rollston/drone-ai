#!/bin/bash
# Launch the two students (one per machine). Called automatically by tilt2/runs/fs3/driver2.sh once each fs3 pick is made (the owner asked for the students).
#   bash runs/student_fast_plan/launch.sh studio TEACHER_A.pt     # s2v: Studio, teacher = fs3a pick (tilt2/runs/fs3a/ckpt_*.pt)
#   (optional 3rd argument: run name, default s2v / s2w)
#   bash runs/student_fast_plan/launch.sh m1max  TEACHER_B_NAME   # s2w: M1 Max, teacher = fs3b pick, e.g. ckpt_00900.pt (already there)
# Start for both: CountStudent p1_regular last.pt (student-extra-layer/runs/pod_p1_20261223/all/p1_regular/last.pt): on the split set
# it is ahead of s2r (split 9.5 vs 5.5 %, element 66 vs 58 %, Studio seeds 11/12) and equal to s2u_regular within noise.
set -eu
cd "$(dirname "$0")/../.."
START_LOCAL=../student-extra-layer/runs/pod_p1_20261223/all/p1_regular/last.pt
MH=charles@Noahs-MacBook-Pro.local
RD=drone-ai-remote/student_fast
case $1 in
  studio)
    mkdir -p runs/teachers runs/start
    [ -f runs/start/p1_regular_last.pt ] || cp "$START_LOCAL" runs/start/p1_regular_last.pt
    [ -f runs/teachers/fs3a_$(basename "$2") ] || cp "$2" runs/teachers/fs3a_$(basename "$2")
    N=${3:-s2v}
    nohup bash runs/student_fast_plan/train.sh $N runs/start/p1_regular_last.pt runs/teachers/fs3a_$(basename "$2") .venv/bin/python 40 800 \
      > runs/student_fast_plan/$N.out 2>&1 &
    echo "$N started, PID $!" ;;
  m1max)
    git archive HEAD -- . ':(exclude)*.mp4' ':(exclude)*.gif' ':(exclude)media' | ssh $MH "mkdir -p ~/$RD && cd ~/$RD && tar xf - && ln -sfn ../dive/.venv .venv && mkdir -p runs/start runs/teachers"
    scp -q "$START_LOCAL" $MH:$RD/runs/start/p1_regular_last.pt
    ssh $MH "cp -n ~/drone-ai-remote/fast/runs/fs3b/$2 ~/$RD/runs/teachers/fs3b_$2 && cd ~/$RD && nohup bash runs/student_fast_plan/train.sh ${3:-s2w} runs/start/p1_regular_last.pt runs/teachers/fs3b_$2 .venv/bin/python 36 800 > runs/${3:-s2w}.out 2>&1 < /dev/null & disown; sleep 2; pgrep -fl 'distill.py --name ${3:-s2w} ' | head -2" ;;
esac
