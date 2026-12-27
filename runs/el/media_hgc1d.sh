#!/bin/bash
# Milestone clips for hgc1d 500 (coordinator, 25 Dec): horizontal gates (3 successes + a dive if one passes; el2c 600 on the same
# courses), then loop-de-loop, multi-loop, hairpin, sliding gates, moving + bobbing blocks. Studio, Metal renderer, off-screen.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
C=runs/hgc1d/ckpt_00500.pt; O=media/hgc1d_500_20261225
SDL_VIDEODRIVER=dummy nice .venv/bin/python -u scripts/elem_media.py --ckpt $C --base runs/el2c/ckpt_00600.pt --out $O --sets hgate2 --courses 512 --successes 3 --index-suffix _hgate > runs/el/media_hgc1d.log 2>&1 &&
SDL_VIDEODRIVER=dummy nice .venv/bin/python -u scripts/elem_media.py --ckpt $C --out $O --sets ldl mloop hairpin mgate movers --courses 256 --no-failures --index-suffix _elements >> runs/el/media_hgc1d.log 2>&1 &&
touch runs/el/MEDIA_HGC1D_DONE
