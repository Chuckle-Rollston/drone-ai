#!/bin/bash
# Daily reel 26 Dec 2026 (coordinator): today's milestone clips, joined on the Studio after the hgc1d render. Order: el2c 600 progress
# set; hgt7e 400 (first passing horizontal-gate teacher); hgc1d 500 (the smooth base); student s3d (student-el agent). 12 s max each.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai; OUT=media/daily_reel/reel_20261226.mp4; RM=media/daily_reel/README_20261226.md
until [ -f runs/el/MEDIA_HGC1D_DONE ] || ! pgrep -f media_hgc1d.sh >/dev/null; do sleep 30; done
[ -f runs/el/MEDIA_HGC1D_DONE ] || { echo "hgc1d render failed"; exit 1; }
[ -e $OUT ] || [ -e $MAIN/$OUT ] && { echo "$OUT exists"; exit 1; }
P=$MAIN/media/progress_el2c_600_20261226; E=media/hgate_solved_hgt7e_400_20261225; H=media/hgc1d_500_20261225; S=$MAIN/media/student_el_s3d_20261225
C=( $P/ldl_el2c_600_success_course7.mp4 $P/mgate_el2c_600_success_course33.mp4 $P/movers_el2c_600_success_course214.mp4 $P/hairpin_el2c_600_success_course1.mp4 )
C+=( $E/hgate2_hgt7e_400_success_course113_0.5x.mp4 $E/hgate2_el2c_600_same_course113.mp4 $(ls $E/mloop_*success*[0-9].mp4 2>/dev/null) )
first=$(ls $H/hgate2_hgc1d_500_success_course*[0-9].mp4 | head -1); fc=${first##*course}; fc=${fc%.mp4}
C+=( ${first%.mp4}_0.5x.mp4 $(ls $H/hgate2_el2c_600_same_course$fc.mp4 2>/dev/null) $(ls $H/hgate2_hgc1d_500_success_course*[0-9].mp4 | tail -n +2) $(ls $H/hgate2_*success_dive*[0-9].mp4 2>/dev/null) )
for k in ldl mloop hairpin mgate movers; do C+=( $(ls $H/${k}_hgc1d_500_success_course*[0-9].mp4 2>/dev/null | head -1) ); done
C+=( $S/power_loop_success.mp4 $S/split_s_success.mp4 $S/hairpin_success.mp4 $S/sliding_gates_success.mp4 $S/moving_obstacles_success.mp4 $S/gap_2m_success.mp4 )
ok=(); for c in "${C[@]}"; do [ -f "$c" ] && ok+=("$c"); done
mkdir -p media/daily_reel
nice bash scripts/daily_reel.sh $OUT 12 "${ok[@]}" || exit 1
{ echo "# Daily reel, 26 Dec 2026"; echo
  echo "Today's milestones: el2c 600 progress clips; hgt7e 400, the first teacher to fly horizontal gates (72.6 % of climbs) and pass"
  echo "the full base rule; hgc1d 500, the smooth new base (horizontal-gate climbs 81.9 %, old_hard 94.5, gen2 87.0, roll/pitch chatter"
  echo "0.025 / 0.028); and the camera student s3d (student-el agent). Each clip is cut to 12 s, 1280x720, 50 fps; joined on the Studio."; echo
  for c in "${ok[@]}"; do echo "- \`${c#$MAIN/}\`"; done; echo
  echo "Numbers: runs/el/report_calm5.md (hgc1d) and report_consol2.md (hgt7e) in worktree elements2; media/hgc1d_500_20261225/README.md."; } > $RM
mkdir -p $MAIN/media/daily_reel; cp -n $OUT $RM $MAIN/media/daily_reel/
echo "$(date '+%d %H:%M') reel done: ${#ok[@]} clips"
