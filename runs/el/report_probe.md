New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgt6/ckpt_00300.pt` | 2 | 36.6 / 0.801 | - / - / - | 21.4 / 63.2 / 0.0 | - / - | - | - / - / - | - | - | - |
| `runs/hgt6/ckpt_00500.pt` | 2 | 31.4 / 0.813 | 40.0 / 72.2 / 1.491 | 25.1 / 72.7 / 0.0 | - / - | - | - / - / - | 66.0 | 61.9 | no: old_hard 66.0 < base 87.9 - 2; gen2 61.9 < base 84.5 - 2 |
| `runs/hgt7/ckpt_00300.pt` | 2 | 31.3 / 0.824 | - / - / - | 20.4 / 63.1 / 1.3 | - / - | - | - / - / - | - | - | - |
| `runs/hgt7/ckpt_00500.pt` | 2 | 37.5 / 0.843 | 46.9 / 77.4 / 1.503 | 35.2 / 79.1 / 0.0 | - / - | - | - / - / - | 77.8 | 71.4 | no: old_hard 77.8 < base 87.9 - 2; gen2 71.4 < base 84.5 - 2 |
| `runs/hgt8/ckpt_00300.pt` | 2 | 37.3 / 0.792 | - / - / - | 9.9 / 38.9 / 1.5 | - / - | - | - / - / - | - | - | - |
| `runs/hgt8/ckpt_00500.pt` | 2 | 34.1 / 0.810 | 51.6 / 82.1 / 1.456 | 15.3 / 48.7 / 0.0 | - / - | - | - / - / - | 78.9 | 73.8 | no: old_hard 78.9 < base 87.9 - 2; gen2 73.8 < base 84.5 - 2 |

**Final: `runs/hgt7/ckpt_00500.pt` (FAILED the pass rule).**
