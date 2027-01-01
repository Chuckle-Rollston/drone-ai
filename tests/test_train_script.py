"""scripts/train.py end to end on the CPU (tiny): periodic checkpoints with --save-every, resumable."""
import os
import subprocess
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_save_every_keeps_separate_resumable_checkpoints(tmp_path):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--name", "t", "--envs", "32", "--iters", "4", "--device", "cpu",
           "--save-every", "2", "--eval-every", "1000", "--eval-episodes", "8", "--set", "horizon=8"]
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    run = tmp_path / "runs" / "t"
    assert sorted(f.name for f in run.glob("ckpt_*.pt")) == ["ckpt_00002.pt", "ckpt_00004.pt"]
    a, b = (torch.load(run / f, map_location="cpu", weights_only=False) for f in ("ckpt_00002.pt", "ckpt_00004.pt"))
    assert a["it"] == 2 and b["it"] == 4
    assert any(not torch.equal(a["net"][k], b["net"][k]) for k in a["net"])          # they are different snapshots
    subprocess.run(cmd[:3] + ["t2", "--resume", str(run / "ckpt_00002.pt")] + cmd[4:], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "runs" / "t2" / "ckpt_00004.pt").exists()
