New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgd1c/ckpt_00300.pt` | 2 | 57.9 / 0.822 | 61.7 / 78.2 / 1.409 | 50.0 / 86.3 / 5.3 | - / - | - | - / - / - | 91.7 | 82.7 | yes |
| `runs/hgd1c/ckpt_00400.pt` | 2 | 58.3 / 0.833 | 62.6 / 81.6 / 1.431 | 50.8 / 85.1 / 5.3 | - / - | - | - / - / - | 93.2 | 84.4 | yes |
| `runs/hgd1c/ckpt_00500.pt` | 2 | 61.4 / 0.838 | 65.5 / 80.8 / 1.417 | 54.6 / 87.9 / 6.5 | 58.0 / 89.0 | 73.4 | 62.8 / 97.5 / 94.5 | 93.7 | 86.0 | yes |
| `runs/hgd2/ckpt_00300.pt` | 2 | 38.4 / 0.892 | 39.7 / 66.3 / 1.430 | 34.5 / 80.5 / 1.0 | - / - | - | - / - / - | 83.2 | 65.0 | no: old_hard 83.2 < base 87.9 - 2; gen2 65.0 < base 84.5 - 2 |
| `runs/hgd2/ckpt_00500.pt` | 2 | 38.4 / 0.882 | 39.3 / 67.4 / 1.421 | 42.8 / 86.4 / 0.0 | - / - | - | - / - / - | 78.6 | 66.3 | no: old_hard 78.6 < base 87.9 - 2; gen2 66.3 < base 84.5 - 2 |
| `runs/hgd2c/ckpt_00300.pt` | 2 | 53.4 / 0.851 | 63.3 / 85.3 / 1.409 | 43.6 / 81.0 / 0.9 | - / - | - | - / - / - | 91.3 | 81.0 | no: gen2 81.0 < base 84.5 - 2 |
| `runs/hgd2c/ckpt_00400.pt` | 2 | 60.7 / 0.859 | 71.1 / 89.4 / 1.411 | 54.9 / 90.7 / 0.7 | - / - | - | - / - / - | 93.5 | 86.2 | yes |
| `runs/hgd2c/ckpt_00500.pt` | 2 | 63.3 / 0.863 | 75.2 / 91.7 / 1.410 | 56.2 / 90.4 / 1.5 | 57.6 / 88.7 | 71.6 | 63.6 / 97.7 / 93.7 | 95.0 | 86.5 | yes |

**Final: `runs/hgd2c/ckpt_00500.pt` (PASS the pass rule).**
