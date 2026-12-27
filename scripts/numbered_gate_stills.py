"""Legibility stills of numbered gates (CourseCfg.numbers) at 2-20 m, 96 px, 100 deg FOV, camera at gate height pitched up to the sign.
python scripts/numbered_gate_stills.py media/numbered_gates/legibility   -> gateNN_DDm.png and sheet_x4.png (rows 2,3,5,7,10,20 m)"""
import sys, os, torch
sys.path.insert(0, '.')
from PIL import Image
from dronerl.course import CourseCfg, CourseState
from dronerl.render import Renderer
from dronerl.mathutils import quat_from_euler
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
cfg = CourseCfg(numbers=True)
nums = [3, 7, 12, 24]
def course(num):
    z = lambda *s: torch.zeros(*s)
    return CourseState(gate_pos=torch.tensor([[[30.0, 0, 2.0], [300, 0, -50]]]), gate_yaw=z(1, 2), cyl_xy=z(1, 4, 2), cyl_r=z(1, 4) + .1,
                       cyl_h=z(1, 4) + .1, cyl_on=z(1, 4).bool(), box_pos=z(1, 2, 3), box_half=z(1, 2, 3) + .1, box_yaw=z(1, 2),
                       box_on=z(1, 2).bool(), start_pos=z(1, 3), start_yaw=z(1))
rows = []
for dist in (2, 3, 5, 7, 10, 20):
    row = []
    for num in nums:
        r = Renderer(cfg, 96, 96, 100, "cpu", supersample=2)
        st = course(num)
        sign_z = 2.0 + cfg.gate_half + cfg.gate_border + 0.75
        # 45 deg uptilt FPV camera, drone level-ish: aim the camera at the sign from dist m in front of the gate, from gate height
        pos = torch.tensor([[30.0 - dist, 0.0, 2.0]])
        import math
        pitch = -math.atan2(sign_z - 2.0, dist)          # nose up so the sign is centred
        q = quat_from_euler(torch.zeros(1), torch.tensor([pitch]), torch.zeros(1))
        rgb, _ = r.render(st, pos, q, gate_num=torch.tensor([[float(num), 99.0]]))
        Image.fromarray(rgb[0].numpy()).save(f"{out}/gate{num:02d}_{dist:02d}m.png")
        row.append(rgb[0])
    rows.append(torch.cat(row, 1))
sheet = torch.cat(rows, 0)
Image.fromarray(sheet.numpy()).resize((sheet.shape[1] * 4, sheet.shape[0] * 4), Image.NEAREST).save(f"{out}/sheet_x4.png")
print("ok")
