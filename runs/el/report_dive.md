New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgc1d/ckpt_00300.pt` | 2 | 56.1 / 0.835 | 65.7 / 82.9 / 1.452 | 43.3 / 79.6 / 10.3 | - / - | - | - / - / - | 92.0 | 83.4 | yes |
| `runs/hgc1d/ckpt_00400.pt` | 2 | 58.6 / 0.847 | 69.3 / 86.4 / 1.445 | 44.0 / 77.8 / 3.7 | - / - | - | - / - / - | 93.0 | 85.2 | yes |
| `runs/hgc1d/ckpt_00500.pt` | 4 | 61.0 / 0.837 | 69.0 / 83.3 / 1.456 | 47.2 / 81.9 / 1.9 | 59.4 / 89.0 | 69.7 | 61.7 / 97.5 / 92.3 | 94.5 | 87.0 | yes |
| `runs/hgd1/ckpt_00300.pt` | 2 | 46.4 / 0.856 | 42.2 / 61.8 / 1.469 | 45.4 / 85.9 / 5.9 | - / - | - | - / - / - | 87.9 | 74.6 | no: gen2 74.6 < base 84.5 - 2 |
| `runs/hgd1/ckpt_00500.pt` | 2 | 48.5 / 0.868 | 49.6 / 69.6 / 1.459 | 46.4 / 83.5 / 11.5 | - / - | - | - / - / - | 87.7 | 76.8 | no: gen2 76.8 < base 84.5 - 2 |
| `runs/hgd1c/ckpt_00300.pt` | 2 | 57.9 / 0.822 | 61.7 / 78.2 / 1.409 | 50.0 / 86.3 / 5.3 | - / - | - | - / - / - | 91.7 | 82.7 | yes |
| `runs/hgd1c/ckpt_00400.pt` | 2 | 58.3 / 0.833 | 62.6 / 81.6 / 1.431 | 50.8 / 85.1 / 5.3 | - / - | - | - / - / - | 93.2 | 84.4 | yes |
| `runs/hgd1c/ckpt_00500.pt` | 2 | 61.4 / 0.838 | 65.5 / 80.8 / 1.417 | 54.6 / 87.9 / 6.5 | 58.0 / 89.0 | 73.4 | 62.8 / 97.5 / 94.5 | 93.7 | 86.0 | yes |

**Final: `runs/hgd1c/ckpt_00500.pt` (PASS the pass rule).**
