| checkpoint | fast success | s/gate | lap s | avg / top speed m/s (succ.) | pl3 time s | split-S time s | pl3 / split rate | old_hard | gen2 |
|---|---|---|---|---|---|---|---|---|---|
| `runs/fs2a/ckpt_00800.pt` | 71.3% | 0.788 | 8.82 | 14.9 / 24.4 | 1.14 | 0.77 | 97% / 99% | 88.6% | - |
| `runs/fs3a/ckpt_00100.pt` | 64.6% | 0.777 | 8.69 | 15.1 / 24.6 | 1.12 | 0.74 | 96% / 97% | - | - |
| `runs/fs3a/ckpt_00200.pt` | 62.5% | 0.782 | 8.77 | 14.9 / 24.7 | 1.10 | 0.73 | 93% / 95% | - | - |
| `runs/fs3a/ckpt_00300.pt` | 61.5% | 0.778 | 8.69 | 15.0 / 24.9 | 1.13 | 0.74 | 95% / 96% | - | - |
| `runs/fs3a/ckpt_00400.pt` | 62.0% | 0.780 | 8.70 | 14.9 / 24.8 | 1.10 | 0.74 | 92% / 96% | - | - |
| `runs/fs3a/ckpt_00500.pt` | 60.3% | 0.779 | 8.64 | 15.0 / 24.9 | 1.13 | 0.75 | 94% / 96% | - | - |
| `runs/fs3a/ckpt_00600.pt` | 60.7% | 0.780 | 8.62 | 15.0 / 25.0 | 1.12 | 0.77 | 93% / 97% | - | - |
| `runs/fs3a/ckpt_00700.pt` | 58.6% | 0.779 | 8.62 | 14.9 / 24.9 | 1.12 | 0.75 | 94% / 96% | - | - |
| `runs/fs3a/ckpt_00800.pt` **(fastest)** **(fastest >= 50%)** | 58.0% | 0.777 | 8.63 | 14.9 / 24.8 | 1.09 | 0.73 | 93% / 96% | 79.4% | - |
| `runs/fs3a/ckpt_00900.pt` | 61.6% | 0.779 | 8.64 | 14.9 / 24.9 | 1.12 | 0.73 | 94% / 96% | - | - |
| `runs/fs3a/ckpt_01000.pt` | 65.6% | 0.779 | 8.68 | 14.9 / 24.8 | 1.12 | 0.72 | 96% / 97% | - | - |
| `runs/fs3b/ckpt_00100.pt` | 62.0% | 0.785 | 8.77 | 14.8 / 24.4 | 1.10 | 0.75 | 92% / 96% | - | - |
| `runs/fs3b/ckpt_00200.pt` | 50.9% | 0.784 | 8.78 | 14.6 / 24.3 | 1.08 | 0.69 | 84% / 89% | - | - |
| `runs/fs3b/ckpt_00300.pt` | 55.7% | 0.778 | 8.69 | 14.8 / 24.7 | 1.09 | 0.71 | 89% / 93% | - | - |
| `runs/fs3b/ckpt_00400.pt` | 56.2% | 0.779 | 8.71 | 14.8 / 24.8 | 1.10 | 0.71 | 88% / 94% | - | - |
| `runs/fs3b/ckpt_00500.pt` | 58.6% | 0.781 | 8.69 | 14.7 / 24.8 | 1.10 | 0.71 | 93% / 94% | - | - |
| `runs/fs3b/ckpt_00600.pt` | 50.9% | 0.785 | 8.77 | 14.6 / 24.7 | 1.10 | 0.72 | 86% / 95% | - | - |
| `runs/fs3b/ckpt_00700.pt` | 45.8% | 0.784 | 8.73 | 14.6 / 24.8 | 1.12 | 0.72 | 85% / 91% | - | - |
| `runs/fs3b/ckpt_00800.pt` **(fastest)** **(fastest >= 50%)** | 50.7% | 0.773 | 8.57 | 14.8 / 24.9 | 1.10 | 0.69 | 90% / 91% | 80.3% | - |
| `runs/fs3b/ckpt_00900.pt` | 59.2% | 0.779 | 8.68 | 14.8 / 24.9 | 1.12 | 0.69 | 93% / 95% | - | - |
| `runs/fs3b/ckpt_01000.pt` | 61.1% | 0.781 | 8.73 | 14.8 / 24.9 | 1.13 | 0.71 | 94% / 95% | - | - |

Picks: {"fs3a": {"fastest": "runs/fs3a/ckpt_00800.pt", "fastest_ok": "runs/fs3a/ckpt_00800.pt", "student": "runs/fs3a/ckpt_00800.pt", "student_rule": "fastest with success >= floor"}, "fs3b": {"fastest": "runs/fs3b/ckpt_00800.pt", "fastest_ok": "runs/fs3b/ckpt_00800.pt", "student": "runs/fs3b/ckpt_00800.pt", "student_rule": "fastest with success >= floor"}}

- fs3a: student teacher `runs/fs3a/ckpt_00800.pt` (fastest with success >= floor)
- fs3b: student teacher `runs/fs3b/ckpt_00800.pt` (fastest with success >= floor)
