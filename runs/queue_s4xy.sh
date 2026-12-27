#!/bin/bash
# s4x / s4y (queued 27 Dec ~23:40): wait for s4u/s4v's knob evals, pick the base (s4t/s4u/s4v at s = 0.5 / 1), then two knob students
# from it differing in teacher only, both --seed 6: s4x sf3h 400 (sf3b fine-tuned on climbing horizontal gates, md5 ccf3eb7f...),
# s4y sf3b 400 (control). s3z mix with horizontal gates raised to the teacher's emphasis: hg_share 0.15 -> 0.3, hg_gates 0.6, hg_max 3,
# hg_climb 0.7 (sf3h's own track settings). 600 it, 512 envs, 8 chunks, lr 5e-5, mid_start 0.3; after_se + knob evals each; then
# hgate2 (seed 11) per checkpoint of both arms and the start -> results/student_el_hg (for switch_cost.py --hg).
cd "$(dirname "$0")/.."
P=.venv/bin/python
until [ -f runs/s4u/KNOB_LAST_DONE ] && [ -f runs/s4v/KNOB_LAST_DONE ]; do sleep 300; done
pick=$($P scripts/pick_student.py s4t-s050 s4t-s100 s4u-s050 s4u-s100 s4v-s050 s4v-s100 | tail -1)
echo "pick: $pick"
tag=$(echo "$pick" | awk '{print $2}'); run=${tag%%-*}; suf=${tag##*_}
src=runs/$run/$([[ $suf == last* ]] && echo last.pt || echo best.pt)
start=runs/start/${run}_${suf}.pt
[ -f "$start" ] || cp -n "$src" "$start"
echo "base $start md5 $(md5 -q $start) $(date)"
MIX="pl3_share=0.35 split_share=0.25 mloop_share=0.1 hp_share=0.12 ldl_share=0.15 hg_share=0.3 hg_gates=0.6 hg_max=3 hg_climb=0.7 level_share=0.4"
MID="mid_start=0.3 mid_frac=0.0,0.95 mid_lat=0.3 mid_speed=10,20"
launch() {
  TRACK_EXTRA="$MIX" SET_EXTRA="$MID" CHUNKS=8 EXTRA="--knob --seed 6" bash runs/train_se.sh $1 $start $2 600 5e-5 512 > runs/$1.out 2>&1 &
  sleep 45
  pid=$(pgrep -f "distill.py --name $1 " | head -1)
  echo "$1 pid $pid knob teacher $2 seed 6 from $start $(date)"
  nohup bash runs/after_se.sh $1 $pid > runs/$1_after.out 2>&1 &
  nohup bash -c "bash runs/knob_eval.sh $1; bash runs/knob_eval_last.sh $1" > runs/$1_knob_eval.out 2>&1 &
}
launch s4x runs/teachers/sf3h_00400.pt
launch s4y runs/teachers/sf3b_00400.pt
until [ -f runs/s4x/AFTER_DONE ] && [ -f runs/s4y/AFTER_DONE ]; do sleep 300; done
$P -u scripts/student_el_eval.py $start --suite full --only hgate2 --seeds 11 --tag ${run}_${suf//[a-z]/} --out-dir results/student_el_hg
for r in s4x s4y; do for i in 100 200 300 400 500 600; do
  ck=runs/$r/ckpt_00$i.pt; [ $i = 600 ] && [ ! -f $ck ] && ck=runs/$r/last.pt
  $P -u scripts/student_el_eval.py $ck --suite full --only hgate2 --seeds 11 --tag ${r}_$i --out-dir results/student_el_hg
done; done
echo "HG_CURVE_DONE $(date)"
