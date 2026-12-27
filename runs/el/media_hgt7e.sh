#!/bin/bash
# Milestone clips for hgt7e 400 (coordinator, 25 Dec): horizontal gates (4 successes + a dive if one passes, el2c 600 on the same
# courses), then loop-de-loop, multi-loop power loop and hairpin successes. Studio, Metal renderer, off-screen.
cd /Users/charlesrollston/Desktop/Python.nosync/drone-ai/.claude/worktrees/elements2
C=runs/hgt7e/ckpt_00400.pt; O=media/hgate_solved_hgt7e_400_20261225
SDL_VIDEODRIVER=dummy nice .venv/bin/python -u scripts/elem_media.py --ckpt $C --base runs/el2c/ckpt_00600.pt --out $O --sets hgate2 --courses 512 --successes 4 --index-suffix _hgate > runs/el/media_hgt7e.log 2>&1 &&
SDL_VIDEODRIVER=dummy nice .venv/bin/python -u scripts/elem_media.py --ckpt $C --out $O --sets ldl mloop hairpin --courses 256 --no-failures --index-suffix _elements >> runs/el/media_hgt7e.log 2>&1 &&
touch runs/el/MEDIA_HGT7E_DONE
