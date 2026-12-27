New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/hgc1d/ckpt_00300.pt` | 2 | 56.1 / 0.835 | 65.7 / 82.9 / 1.452 | 43.3 / 79.6 / 10.3 | - / - | - | - / - / - | 92.0 | 83.4 | yes |
| `runs/hgc1d/ckpt_00400.pt` | 2 | 58.6 / 0.847 | 69.3 / 86.4 / 1.445 | 44.0 / 77.8 / 3.7 | - / - | - | - / - / - | 93.0 | 85.2 | yes |
| `runs/hgc1d/ckpt_00500.pt` | 4 | 61.0 / 0.837 | 69.0 / 83.3 / 1.456 | 47.2 / 81.9 / 1.9 | 59.4 / 89.0 | 69.7 | 61.7 / 97.5 / 92.3 | 94.5 | 87.0 | yes |
| `runs/hgs1/ckpt_00200.pt` | 2 | 57.1 / 0.808 | 67.3 / 85.2 / 1.405 | 45.6 / 82.5 / 2.7 | - / - | - | - / - / - | 91.0 | 85.3 | yes |
| `runs/hgs1/ckpt_00300.pt` | 2 | 59.0 / 0.799 | 70.4 / 87.3 / 1.399 | 45.3 / 82.3 / 7.3 | - / - | - | - / - / - | 92.1 | 85.8 | yes |
| `runs/hgs1/ckpt_00400.pt` | 2 | 60.9 / 0.792 | 74.0 / 89.9 / 1.424 | 47.7 / 83.6 / 5.4 | 55.8 / 88.3 | 71.9 | 60.7 / 96.4 / 92.2 | 92.5 | 86.7 | yes |
| `runs/hgs2/ckpt_00200.pt` | 2 | 56.6 / 0.786 | 69.3 / 87.5 / 1.391 | 44.8 / 82.1 / 4.9 | - / - | - | - / - / - | 90.5 | 83.6 | yes |
| `runs/hgs2/ckpt_00300.pt` | 2 | 58.8 / 0.783 | 73.0 / 91.1 / 1.390 | 45.1 / 83.1 / 6.2 | - / - | - | - / - / - | 91.1 | 85.5 | yes |
| `runs/hgs2/ckpt_00400.pt` | 2 | 60.8 / 0.780 | 75.6 / 91.9 / 1.394 | 47.9 / 82.6 / 2.8 | 54.8 / 87.1 | 73.6 | 62.6 / 95.0 / 91.3 | 92.3 | 87.0 | yes |

**Final: `runs/hgc1d/ckpt_00500.pt` (PASS the pass rule).**
