New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgt7/ckpt_00300.pt` | 2 | 31.3 / 0.824 | - / - / - | 20.4 / 63.1 / 1.3 | - / - | - | - / - / - | - | - | - |
| `runs/hgt7/ckpt_00500.pt` | 2 | 37.5 / 0.843 | 46.9 / 77.4 / 1.503 | 35.2 / 79.1 / 0.0 | - / - | - | - / - / - | 77.8 | 71.4 | no: old_hard 77.8 < base 87.9 - 2; gen2 71.4 < base 84.5 - 2 |
| `runs/hgt7c/ckpt_00300.pt` | 2 | 49.9 / 0.807 | 66.4 / 91.5 / 1.482 | 31.5 / 74.4 / 1.0 | - / - | - | - / - / - | 86.4 | 81.0 | no: gen2 81.0 < base 84.5 - 2 |
| `runs/hgt7c/ckpt_00400.pt` | 2 | 52.3 / 0.802 | 69.3 / 90.2 / 1.483 | 33.0 / 72.4 / 0.0 | - / - | - | - / - / - | 87.5 | 82.4 | no: gen2 82.4 < base 84.5 - 2 |
| `runs/hgt7c/ckpt_00500.pt` | 2 | 52.7 / 0.801 | 69.0 / 89.3 / 1.491 | 31.5 / 72.8 / 1.0 | 55.5 / 88.5 | 65.4 | 53.3 / 88.3 / 89.5 | 88.9 | 81.9 | no: gen2 81.9 < base 84.5 - 2 |
| `runs/hgt7d/ckpt_00300.pt` | 2 | 43.9 / 0.816 | 57.6 / 82.3 / 1.450 | 25.6 / 67.3 / 1.0 | - / - | - | - / - / - | 82.8 | 76.6 | no: old_hard 82.8 < base 87.9 - 2; gen2 76.6 < base 84.5 - 2 |
| `runs/hgt7d/ckpt_00400.pt` | 2 | 45.8 / 0.806 | 61.0 / 81.9 / 1.455 | 27.9 / 73.1 / 1.0 | - / - | - | - / - / - | 86.0 | 77.7 | no: gen2 77.7 < base 84.5 - 2 |
| `runs/hgt7d/ckpt_00500.pt` | 2 | 47.0 / 0.808 | 61.1 / 84.4 / 1.460 | 27.3 / 72.3 / 1.0 | 48.7 / 86.2 | 62.0 | 48.4 / 86.3 / 90.4 | 85.5 | 77.8 | no: old_hard 85.5 < base 87.9 - 2; gen2 77.8 < base 84.5 - 2 |

**Final: `runs/hgt7c/ckpt_00500.pt` (FAILED the pass rule).**
