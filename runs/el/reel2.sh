#!/bin/bash
# Daily reel 25 Dec 2026, joined on the M1 Pro (under its lock): hd1b hard_courses (20 gates, hairpin multi-loop, moving), ldl clips
# (el1a 900, el2a 1000), el2a horizontal-gate pass, el2a / el3a sliding gates and movers, a horizontal-gate failure, and the passing
# consolidation pick's ldl / sliding-gate / mixed clips. 12 s max each. media/daily_reel/reel_20261225.mp4 + README (never overwritten).
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai; D=runs/el; R=charlesrollston@charless-MacBook-Pro.local; RD=drone-ai-remote/elements2
while pgrep -f "media_fix3.sh" >/dev/null; do sleep 60; done
OUT=media/daily_reel/reel_20261225.mp4
[ -e $OUT ] || [ -e $MAIN/$OUT ] && { echo "$OUT exists"; exit 1; }
H=$MAIN/media/hard_courses; E2=media/elements_el2a_1000_20261225; E3=media/elements_el3a_800_20261225; HF=media/hgate_failures_el2a_1000_20261225
C=( "$H/hd1b_1200_20gates_course179_20gates_lap17.68s.mp4" "$H/hd1b_1200_hairpin_course311_17gates_lap12.36s_multi-loop_gates8-14_SLOWMO_0.25x.mp4"
    "$H/hd1b_1200_moving_course856_9gates_lap7.04s.mp4" "$MAIN/media/ldl_el1a_900_20261225/ldl_el1a_900_success_course7.mp4"
    $E2/ldl_el2a_1000_success_course7_0.5x.mp4 $E2/hgate2_el2a_1000_success_course105_0.5x.mp4 $E2/mgate_el2a_1000_success_course217.mp4 )
C+=( $(ls $E2/movers_*success*[0-9].mp4 $E3/mgate_*success*[0-9].mp4 $E3/movers_*success*[0-9].mp4 2>/dev/null) )
C+=( $(ls $HF/*frame_hit*_0.5x.mp4 2>/dev/null | head -1) )
for P in $(awk '$3=="pass"{print $2}' $D/picks4 2>/dev/null); do
  T=$(echo $P | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
  C+=( $(ls media/elements_${T}_*/ldl_*success*[0-9].mp4 media/elements_${T}_*/mgate_*success*[0-9].mp4 media/elements_${T}_*/everything2_*success*[0-9].mp4 2>/dev/null) )
done
ok=(); rel=(); i=0
ssh $R "mkdir -p ~/$RD/reel_in/20261225 ~/$RD/media/daily_reel"
for c in "${C[@]}"; do [ -f "$c" ] || continue; ok+=("$c"); n=$(printf %02d $i)_$(basename "$c"); rsync -a "$c" $R:$RD/reel_in/20261225/$n; rel+=("reel_in/20261225/$n"); i=$((i+1)); done
ssh $R "cd ~/$RD && until mkdir ~/drone-ai-remote/.m1pro_lock 2>/dev/null; do sleep 60; done; bash scripts/daily_reel.sh $OUT 12 ${rel[*]}; rmdir ~/drone-ai-remote/.m1pro_lock" || exit 1
mkdir -p media/daily_reel; rsync -a --ignore-existing $R:$RD/$OUT media/daily_reel/
{ echo "# Daily reel, 25 Dec 2026"; echo; echo "Clips (each cut to 12 s, 1280x720, 50 fps; joined on the M1 Pro), in order:"; echo
  for c in "${ok[@]}"; do echo "- \`${c#$MAIN/}\`"; done; echo
  echo "Context: runs/el/report_el4.md (el2c / el3c consolidation) and report_hgt.md (horizontal-gate shaping test) in worktree elements2."; } > media/daily_reel/README_20261225.md
mkdir -p $MAIN/media/daily_reel; cp -n $OUT media/daily_reel/README_20261225.md $MAIN/media/daily_reel/
echo "$(date '+%d %H:%M') reel done: ${#ok[@]} clips"
