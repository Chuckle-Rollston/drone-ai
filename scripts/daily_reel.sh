#!/bin/bash
# Daily highlight reel: bash scripts/daily_reel.sh OUT.mp4 MAXSEC clip1.mp4 clip2.mp4 ...
# Each clip is cut to at most MAXSEC seconds, scaled/padded to 1280x720 at 50 fps, and the clips are joined (H.264, no audio).
# Refuses to overwrite OUT.
set -e
OUT=$1; MAX=$2; shift 2
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
FF=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
args=(); fc=""; i=0
for c in "$@"; do
  args+=(-t "$MAX" -i "$c")
  fc+="[$i:v]scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=50,setsar=1[v$i];"
  i=$((i+1))
done
for j in $(seq 0 $((i-1))); do fc+="[v$j]"; done
fc+="concat=n=$i:v=1:a=0[out]"
mkdir -p "$(dirname "$OUT")"
nice "$FF" -loglevel error "${args[@]}" -filter_complex "$fc" -map "[out]" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p "$OUT"
echo "$OUT: $i clips"
