#!/bin/bash
# Hard-course teachers, unattended driver (24 Dec 2026). Log runs/hard/driver.log; markers in runs/hard/ (a stage's marker skips it on
# a rerun): h1.started, h2.started, h2.synced, evals/<run>_<it>.done, base.done, report.done, videos.done, ALL_DONE.
#  1. H1 = hd1a on the Studio as soon as s2x (distill.py --name s2x) has exited: fs3a ckpt_01000, mix mloop 0.3 / hp 0.22 / long 0.35.
#  2. H2 = hd1b on the M1 Max (~/drone-ai-remote/hard) as soon as s2y has exited there: same, seed 142, mloop 0.4 / hp 0.3 (rates
#     not raised: Task 1 found thrust, not rate, saturation). Checkpoints copied back to runs/hd1b/ every 10 min.
#  3. Studio evaluations as checkpoints appear (one machine for every comparison): every 200 iterations hard + fast + split + pl3 sets,
#     seeds 11/12 (results/hard/eval_studio.jsonl); 800/1000/1200 also old_hard + gen2 (results/gen/fs_studio_*.json); 1200 also the
#     mloop / hairpin / moving / long sets. The base fs3a 1000 on fast / split / pl3 once.
#  4. scripts/hard_report.py -> runs/hard/report.md / report.json, runs/hard/FINAL (pass rule against the base).
#  5. Videos of the final teacher: scripts/hard_media.py -> media/hard_courses/ (+README), cp -n to the main repo.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/tilt2
D=runs/hard
PY=.venv/bin/python
MH=charles@Noahs-MacBook-Pro.local
RD=drone-ai-remote/hard
BASE=runs/fs3a/ckpt_01000.pt
EV=results/hard/eval_studio.jsonl
MAIN=/Users/charlesrollston/Desktop/Python.nosync/drone-ai
mkdir -p $D/evals
log() { echo "$(date '+%d %H:%M:%S') $*"; }
m1_running() { local r; r=$(ssh -o ConnectTimeout=20 $MH "pgrep -f '$1'" 2>/dev/null) && return 0; ssh -o ConnectTimeout=20 $MH true 2>/dev/null || return 0; return 1; }

# ---- 1. H1 on the Studio
if [ ! -f $D/h1.started ]; then
  while pgrep -f 'distill.py --name [s]2x ' >/dev/null; do sleep 120; done
  log "s2x has exited; launching hd1a on the Studio"
  mkdir -p runs/hd1a
  nohup bash $D/train_arm.sh hd1a $BASE 141 mps 0.3 0.22 0.35 > runs/hd1a/train.log 2>&1 &
  echo $! > $D/h1.pid
  touch $D/h1.started
  log "hd1a PID $(cat $D/h1.pid)"
fi

# ---- 2. H2 on the M1 Max (background: wait, launch, then copy back)
if [ ! -f $D/h2.synced ]; then
  (
    if [ ! -f $D/h2.started ]; then
      while m1_running 'distill.py --name [s]2y '; do sleep 300; done
      log "s2y has exited on the M1 Max; launching hd1b there"
      ssh $MH "cd ~/$RD && mkdir -p runs/hd1b && nohup bash runs/hard/train_arm.sh hd1b runs/hard_base/fs3a_ckpt_01000.pt 142 mps 0.4 0.3 0.35 > runs/hd1b/train.log 2>&1 & echo \$! > runs/hd1b/pid"
      touch $D/h2.started
      log "hd1b started on the M1 Max (PID $(ssh $MH "cat drone-ai-remote/hard/runs/hd1b/pid"))"
      sleep 120
    fi
    mkdir -p runs/hd1b
    while m1_running 'train.py --name [h]d1b '; do rsync -a --exclude src $MH:$RD/runs/hd1b/ runs/hd1b/ 2>/dev/null; sleep 600; done
    rsync -a --exclude src $MH:$RD/runs/hd1b/ runs/hd1b/
    touch $D/h2.synced
    log "hd1b finished and copied back: $(tail -1 runs/hd1b/train.log)"
  ) >> $D/driver.log 2>&1 &
fi

# ---- 3. evaluations
evalck() {   # run it
  local c=runs/$1/ckpt_$(printf %05d $2).pt m=$D/evals/$1_$2.done
  [ -f $m ] && return 0
  [ -f $c ] || return 1
  sleep 30   # a checkpoint just copied: let the file settle
  log "evaluating $c"
  nice $PY -u scripts/hard_eval.py $c --sets hard fast split pl3 --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  if [ $2 -ge 800 ]; then nice bash runs/fs1/eval_ck.sh gen $c >> $D/evals.log 2>&1; fi
  if [ $2 -eq 1200 ]; then nice $PY -u scripts/hard_eval.py $c --sets mloop hairpin moving long --seeds 11 12 --out $EV >> $D/evals.log 2>&1; fi
  touch $m
  log "done $c"
}
if [ ! -f $D/base.done ]; then
  nice $PY -u scripts/hard_eval.py $BASE runs/fs2a/ckpt_00800.pt --sets fast split pl3 --seeds 11 12 --out $EV >> $D/evals.log 2>&1
  touch $D/base.done; log "base sets done"
fi
while true; do
  all=1
  for r in hd1a hd1b; do
    for it in 200 400 600 800 1000 1200; do
      evalck $r $it || all=0
    done
  done
  [ $all = 1 ] && break
  if ! pgrep -f 'train.py --name [h]d1a ' >/dev/null && [ -f $D/h1.started ] && [ ! -f runs/hd1a/ckpt_01200.pt ]; then
    log "WARNING: hd1a is not running and has no ckpt_01200 (see runs/hd1a/train.log)"; touch $D/hd1a.FAILED_EARLY
  fi
  [ -f $D/hd1a.FAILED_EARLY ] && [ -f $D/h2.synced ] && [ ! -f runs/hd1b/ckpt_01200.pt ] && { log "both arms stopped early"; break; }
  [ -f $D/hd1a.FAILED_EARLY ] && [ -f $D/h2.synced ] && [ -f $D/evals/hd1b_1200.done ] && break
  sleep 300
done

# ---- 4. report
$PY scripts/hard_report.py --evals $EV --base $BASE --runs hd1a hd1b --json $D/report.json --md $D/report.md > /dev/null
$PY -c "import json; d=json.load(open('$D/report.json')); open('$D/FINAL','w').write(f\"{d['final']} {d['status']}\n\")"
touch $D/report.done
log "report: $(cat $D/FINAL)"

# ---- 5. videos
if [ ! -f $D/videos.done ]; then
  F=$(cut -d' ' -f1 $D/FINAL)
  T=$(echo $F | sed 's|runs/||; s|/ckpt_0*|_|; s|\.pt$||')
  mkdir -p media/hard_courses
  [ -f media/hard_courses/README.md ] || printf '# Hard courses: multi-loop power loops, 180-degree hairpins, moving obstacles, 20+ gates\n\nTeacher (privileged state) flights on results/hard/hard.pt (scripts/hard_media.py). Real-time clips of whole courses and 0.25x clips of each element. Numbers: runs/hard/report.md (tilt2 worktree).\n' > media/hard_courses/README.md
  nice $PY -u scripts/hard_media.py --ckpt $F --tag $T --out media/hard_courses >> $D/videos.log 2>&1
  cp $D/report.md media/hard_courses/report_${T}.md 2>/dev/null
  mkdir -p $MAIN/media/hard_courses
  cp -n media/hard_courses/* $MAIN/media/hard_courses/ 2>/dev/null
  touch $D/videos.done
  log "videos in media/hard_courses (copied with cp -n to $MAIN/media/hard_courses)"
fi
log "ALL DONE"
touch $D/ALL_DONE
