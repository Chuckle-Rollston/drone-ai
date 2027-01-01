New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/ctx/ct3b/ckpt_00300.pt` | 2 | 54.3 / 0.777 | 68.8 / 84.5 / 1.420 | 2.1 / 12.3 / 4.0 | 58.6 / 89.4 | 72.9 | 63.1 / 98.4 / 90.9 | 93.6 | 87.2 | yes |
| `runs/hgc1/ckpt_00300.pt` | 2 | 28.7 / 0.904 | 31.2 / 63.1 / 1.516 | 23.0 / 69.7 / 4.8 | - / - | - | - / - / - | 74.6 | 58.8 | no: old_hard 74.6 < base 87.9 - 2; gen2 58.8 < base 84.5 - 2 |
| `runs/hgc1/ckpt_00500.pt` | 2 | 31.0 / 0.902 | 23.9 / 43.5 / 1.485 | 32.5 / 80.3 / 4.2 | 33.8 / 82.2 | 43.0 | 33.3 / 89.7 / 86.0 | 76.4 | 59.4 | no: old_hard 76.4 < base 87.9 - 2; gen2 59.4 < base 84.5 - 2 |
| `runs/hgc1c/ckpt_00300.pt` | 2 | 55.1 / 0.860 | 65.0 / 83.5 / 1.442 | 41.5 / 79.8 / 5.5 | - / - | - | - / - / - | 92.2 | 83.0 | yes |
| `runs/hgc1c/ckpt_00400.pt` | 2 | 55.7 / 0.850 | 67.0 / 85.7 / 1.450 | 40.7 / 77.3 / 7.1 | - / - | - | - / - / - | 93.6 | 84.2 | yes |
| `runs/hgc1c/ckpt_00500.pt` | 2 | 57.9 / 0.852 | 68.8 / 86.4 / 1.444 | 42.8 / 78.8 / 5.3 | 54.4 / 87.9 | 70.2 | 57.5 / 97.1 / 88.8 | 94.1 | 85.0 | yes |
| `runs/hgc1d/ckpt_00300.pt` | 2 | 56.1 / 0.835 | 65.7 / 82.9 / 1.452 | 43.3 / 79.6 / 10.3 | - / - | - | - / - / - | 92.0 | 83.4 | yes |
| `runs/hgc1d/ckpt_00400.pt` | 2 | 58.6 / 0.847 | 69.3 / 86.4 / 1.445 | 44.0 / 77.8 / 3.7 | - / - | - | - / - / - | 93.0 | 85.2 | yes |
| `runs/hgc1d/ckpt_00500.pt` | 2 | 61.0 / 0.837 | 69.0 / 83.3 / 1.456 | 47.2 / 81.9 / 1.9 | 59.4 / 89.0 | 69.7 | 61.7 / 97.5 / 92.3 | 94.5 | 87.0 | yes |
| `runs/hgt7e/ckpt_00200.pt` | 2 | 50.1 / 0.800 | 68.9 / 89.7 / 1.455 | 26.4 / 65.2 / 1.0 | - / - | - | - / - / - | 85.6 | 80.4 | no: old_hard 85.6 < base 87.9 - 2; gen2 80.4 < base 84.5 - 2 |
| `runs/hgt7e/ckpt_00300.pt` | 2 | 53.3 / 0.793 | 68.9 / 88.9 / 1.453 | 32.4 / 75.3 / 1.0 | - / - | - | - / - / - | 88.9 | 82.5 | yes |
| `runs/hgt7e/ckpt_00400.pt` | 2 | 56.1 / 0.794 | 71.4 / 91.4 / 1.467 | 31.2 / 72.6 / 2.1 | 54.9 / 88.3 | 68.8 | 57.4 / 92.3 / 89.5 | 89.8 | 83.0 | yes |

**Final: `runs/hgc1d/ckpt_00500.pt` (PASS the pass rule).**
