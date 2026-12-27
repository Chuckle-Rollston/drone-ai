#!/bin/bash
# s2e vs student.pt vs s2d on the M1 Max; one jsonl, rows appended
cd ~/drone-ai-remote/student
PY=.venv/bin/python; O=results/s2e_compare.jsonl; C="scripts/compare_students.py --episodes 2000 --out $O"
$PY $C checkpoints/student.pt --courses two --cases nominal fov lat50
$PY $C runs/s2e/best.pt --numbers --window --courses two --cases nominal fov lat50 true nocorrect nodetector inject inject_nocorrect nonumbers blank
$PY $C runs/s2d/best.pt --window --courses two --cases nominal fov
$PY $C runs/s2e/best.pt --numbers --window --courses long --cases nominal true nodetector nonumbers
$PY $C checkpoints/student.pt --courses long --cases nominal
$PY $C runs/s2d/best.pt --window --courses long --cases nominal
$PY $C runs/s2e/best.pt --numbers --window --courses long --seeds 11 --cases inject inject_nocorrect nocorrect blank
echo ALLDONE
