#!/bin/bash
# fs3 unattended driver (Studio): wait for fs3a (Studio) -> evaluate its checkpoints on the fast set (seeds 11/12) -> wait for fs3b
# (M1 Max), copy it back, evaluate -> report (per-arm fastest, fastest with fast-set success >= 50 %, speed-vs-success curve) ->
# old_hard + gen2 for the picks -> 3-way side-by-side clips (fs2a 800 | fs3a | fs3b, the >= 50 % picks) into media/fast_long_v2/
# (new folder, never overwrites), README, cp -n into the main repo. Stages leave .done markers; log runs/fs3/driver.log.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
E=runs/fs1/eval_ck.sh
BASE=runs/fs2a/ckpt_00800.pt
MH=charles@Noahs-MacBook-Pro.local
RD=drone-ai-remote/fast
EV=results/fast/eval_fs_studio.jsonl
D=runs/fs3
log() { echo "$(date '+%d %H:%M:%S') $*"; }
done_fast() { grep -q "\"checkpoint\": \"$1\", \"set\": \"fast\", \"seed\": $2," $EV 2>/dev/null; }
fast() { for s in 11 12; do done_fast $1 $s || bash $E fast $1 $s; done; }
pull() { rsync -a --include='ckpt_*.pt' --include='last.pt' --include='best.pt' --include='metrics.jsonl' --exclude='*' $MH:$RD/runs/fs3b/ runs/fs3b/ 2>/dev/null; rsync -a $MH:$RD/runs/fs3b.log runs/fs3b/train.log 2>/dev/null; }
m1_running() { local r; r=$(ssh -o ConnectTimeout=20 $MH "pgrep -f 'train.py --name [f]s3b '" 2>/dev/null) && return 0; ssh -o ConnectTimeout=20 $MH true 2>/dev/null || return 0; return 1; }  # unreachable counts as running
mkdir -p runs/fs3b
if [ ! -f $D/evala.done ]; then
  while pgrep -f 'train.py --name [f]s3a ' >/dev/null; do sleep 60; done
  log "fs3a finished; evaluating"
  for c in $(ls runs/fs3a/ckpt_*.pt | sort); do fast $c; done
  touch $D/evala.done
fi
if [ ! -f $D/evalb.done ]; then
  while m1_running; do pull; for c in $(ls runs/fs3b/ckpt_*.pt 2>/dev/null | sort); do [ -n "$(find $c -mmin +3)" ] && fast $c; done; sleep 300; done
  pull
  log "fs3b finished; evaluating"
  for c in $(ls runs/fs3b/ckpt_*.pt | sort); do fast $c; done
  touch $D/evalb.done
fi
if [ ! -f $D/report.done ]; then
  for c in $(.venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --stage picks); do bash $E gen $c; done
  .venv/bin/python scripts/fs3_report.py --evals $EV --base $BASE --json $D/report.json --md $D/report.md --png $D/speed_vs_success.png
  log "report written"
  touch $D/report.done
fi
if [ ! -f $D/videos.done ]; then
  PA=$(.venv/bin/python -c "import json;p=json.load(open('$D/report.json'))['picks'];print(p['fs3a']['fastest_ok'] or p['fs3a']['fastest'])")
  PB=$(.venv/bin/python -c "import json;p=json.load(open('$D/report.json'))['picks'];print(p['fs3b']['fastest_ok'] or p['fs3b']['fastest'])")
  ta=$(echo $PA | sed 's|runs/||; s|/ckpt_0*|_it|; s|\.pt$||'); tb=$(echo $PB | sed 's|runs/||; s|/ckpt_0*|_it|; s|\.pt$||')
  log "videos: $PA $PB"
  mkdir -p media/fast_long_v2
  .venv/bin/python -u scripts/fast_media3.py --ckpts $BASE $PA $PB --tags fs2a_it800 $ta $tb --out media/fast_long_v2 --n 3
  cp $D/speed_vs_success.png media/fast_long_v2/speed_vs_success.png 2>/dev/null
  {
    echo "# Speed teachers fs3a (fast but safe) and fs3b (speed over everything), 24 Dec 2026"
    echo
    echo "Both fine-tuned from fs2a ckpt_00800 on the fs2 course mix, 1000 iterations (commit 5d57aed; runs/fs3/arms.sh)."
    echo "fs3a: gate-time bonus 60, lap-speed success bonus 50 (per gate, 0 at 1.0 s/gate), near-miss cost 0.5 below 0.3 m, crash 30."
    echo "fs3b: gate-time bonus 120, lap-speed success bonus 150, crash 5, smoothness 1/10, no body-rate cost."
    echo "Success rule (all gates, then 0.5 s later slow and above 0.5 m) unchanged. Clips: left fs2a 800, middle $ta, right $tb"
    echo "(each arm's fastest checkpoint with fast-set success >= 50 %). All numbers on the Mac Studio, fast set seeds 11/12."
    echo
    cat $D/report.md
    echo
    echo "![speed vs success](speed_vs_success.png)"
    echo
    echo "Clips:"
    for f in $(ls media/fast_long_v2/*.mp4); do echo "- \`$(basename $f)\`"; done
  } > media/fast_long_v2/README.md.new
  [ -f media/fast_long_v2/README.md ] && mv media/fast_long_v2/README.md.new media/fast_long_v2/README_$(date +%H%M).md || mv media/fast_long_v2/README.md.new media/fast_long_v2/README.md
  MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai/media/fast_long_v2
  mkdir -p $MAIN
  cp -n media/fast_long_v2/* $MAIN/
  touch $D/videos.done
fi
log "ALL DONE"
touch $D/ALL_DONE
