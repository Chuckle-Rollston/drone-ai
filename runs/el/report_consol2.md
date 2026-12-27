New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgt7c/ckpt_00300.pt` | 2 | 49.9 / 0.807 | 66.4 / 91.5 / 1.482 | 31.5 / 74.4 / 1.0 | - / - | - | - / - / - | 86.4 | 81.0 | no: gen2 81.0 < base 84.5 - 2 |
| `runs/hgt7c/ckpt_00400.pt` | 2 | 52.3 / 0.802 | 69.3 / 90.2 / 1.483 | 33.0 / 72.4 / 0.0 | - / - | - | - / - / - | 87.5 | 82.4 | no: gen2 82.4 < base 84.5 - 2 |
| `runs/hgt7c/ckpt_00500.pt` | 2 | 52.7 / 0.801 | 69.0 / 89.3 / 1.491 | 31.5 / 72.8 / 1.0 | 55.5 / 88.5 | 65.4 | 53.3 / 88.3 / 89.5 | 88.9 | 81.9 | no: gen2 81.9 < base 84.5 - 2 |
| `runs/hgt7e/ckpt_00200.pt` | 2 | 50.1 / 0.800 | 68.9 / 89.7 / 1.455 | 26.4 / 65.2 / 1.0 | - / - | - | - / - / - | 85.6 | 80.4 | no: old_hard 85.6 < base 87.9 - 2; gen2 80.4 < base 84.5 - 2 |
| `runs/hgt7e/ckpt_00300.pt` | 2 | 53.3 / 0.793 | 68.9 / 88.9 / 1.453 | 32.4 / 75.3 / 1.0 | - / - | - | - / - / - | 88.9 | 82.5 | yes |
| `runs/hgt7e/ckpt_00400.pt` | 2 | 56.1 / 0.794 | 71.4 / 91.4 / 1.467 | 31.2 / 72.6 / 2.1 | 54.9 / 88.3 | 68.8 | 57.4 / 92.3 / 89.5 | 89.8 | 83.0 | yes |
| `runs/hgt7f/ckpt_00200.pt` | 2 | 51.4 / 0.794 | 63.4 / 82.6 / 1.487 | 28.6 / 68.4 / 1.9 | - / - | - | - / - / - | 89.2 | 80.7 | no: gen2 80.7 < base 84.5 - 2 |
| `runs/hgt7f/ckpt_00300.pt` | 2 | 52.5 / 0.791 | 62.7 / 83.1 / 1.469 | 25.6 / 66.8 / 4.1 | - / - | - | - / - / - | 88.9 | 81.6 | no: gen2 81.6 < base 84.5 - 2 |
| `runs/hgt7f/ckpt_00400.pt` | 2 | 52.1 / 0.792 | 62.9 / 82.6 / 1.480 | 28.2 / 68.7 / 3.9 | 52.8 / 87.2 | 68.1 | 52.9 / 87.7 / 86.7 | 88.9 | 82.9 | yes |

**Final: `runs/hgt7e/ckpt_00400.pt` (PASS the pass rule).**
