New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of horizontal / sliding gates passed once reached.

| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate | movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `runs/el2c/ckpt_00600.pt` | 2 | 51.7 / 0.761 | 71.4 / 87.7 / 1.414 | 1.2 / 10.6 / 3.8 | 53.8 / 87.5 | 71.1 | 60.1 / 94.7 / 89.2 | 87.9 | 84.5 | base |
| `runs/ctx/ct1b/ckpt_00300.pt` | 2 | 56.1 / 0.784 | 74.3 / 86.2 / 1.440 | 1.5 / 13.8 / 3.7 | 63.5 / 90.3 | 75.8 | 67.8 / 97.8 / 91.8 | 95.7 | 89.4 | yes |
| `runs/ctx/ct2a/ckpt_00300.pt` | 2 | 58.9 / 0.824 | 81.0 / 92.2 / 1.433 | 1.9 / 15.2 / 0.0 | 63.1 / 90.0 | 77.4 | 70.9 / 97.3 / 91.3 | 95.1 | 90.5 | yes |
| `runs/ctx/ct3b/ckpt_00300.pt` | 2 | 54.3 / 0.777 | 68.8 / 84.5 / 1.420 | 2.1 / 12.3 / 4.0 | 58.6 / 89.4 | 72.9 | 63.1 / 98.4 / 90.9 | 93.6 | 87.2 | yes |

**Final: `runs/ctx/ct2a/ckpt_00300.pt` (PASS the pass rule).**
