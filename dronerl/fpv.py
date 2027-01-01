"""FPV pictures for live flying, drawn in a separate process so that drawing never delays the 100 Hz physics.

The two cannot share a process: torch runs both on one CPU thread pool, and a physics step that waits behind a 5 ms picture
took 49 ms (measured). The worker owns a Renderer compiled for the CPU (or MPS), receives the pose of each frame through a pipe and
writes the picture into shared memory. Course objects are culled to the nearest ones (live.nearest).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from multiprocessing import shared_memory

import numpy as np


def make_renderer(course, W, H, fov, device="cpu", compile=True):
    """(course state, Renderer) for a courses.to_arrays() dict. The state carries gate_pitch / gate_roll, and the renderer draws
    them whenever the course has a tilted or flat gate (track.cfg_tilted of the layout)."""
    from .courses import from_arrays
    from .render import Renderer
    from .track import TrackCfg
    state = from_arrays([course])
    rend = Renderer(TrackCfg(layout=state, marks=False), W, H, fov, device, compile=compile)   # culling reorders gates: no marks
    rend.appearance = {k: v.clone() for k, v in rend.appearance.items()}
    return state, rend


def draw(state, rend, pos, quat, uptilt, device="cpu"):
    """The FPV picture (H,W,3) uint8 from a drone at pos (3,) with attitude quat (4,), as the live view draws it: camera tilted up
    by uptilt degrees, nearest objects only (live.nearest)."""
    import torch
    from .live import nearest
    from .mathutils import quat_rotate
    from .render import BOX_COLORS, CYL_COLORS, fpv_camera_pose
    CYL, BOX, X = torch.tensor(CYL_COLORS), torch.tensor(BOX_COLORS), torch.tensor([[1.0, 0.0, 0.0]])
    pos, quat = torch.as_tensor(pos, dtype=torch.float32)[None], torch.as_tensor(quat, dtype=torch.float32)[None]
    cam, cq = fpv_camera_pose(pos, quat, uptilt)
    st, ci, bi = nearest(state, cam[0], quat_rotate(cq, X)[0])
    rend.appearance["cyl"] = CYL[ci % 4][None].to(device)          # colour follows the obstacle, not the slot
    rend.appearance["box"] = BOX[bi % 2][None].to(device)
    st = type(st)(**{k: v.to(device) for k, v in vars(st).items()})
    rgb, _ = rend.render(st, cam.to(device), cq.to(device))
    return rgb[0].cpu().numpy()


def _worker(conn, shm_name, W, H, fov, uptilt, device, threads):
    import torch
    torch.set_num_threads(threads)
    shm = shared_memory.SharedMemory(name=shm_name)
    out = np.ndarray((H, W, 3), dtype=np.uint8, buffer=shm.buf)
    rend = state = None
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "quit":
                break
            if msg[0] == "course":
                state, rend = make_renderer(msg[1], W, H, fov, device)
                continue
            _, pos, quat, tag = msg
            t0 = time.perf_counter()
            out[:] = draw(state, rend, pos, quat, uptilt, device)
            conn.send((tag, time.perf_counter() - t0))
    finally:
        del out
        shm.close()


class FPVProcess:
    def __init__(self, W, H, fov=110.0, uptilt=30.0, device="cpu", threads=8):
        self.W, self.H = W, H
        self.shm = shared_memory.SharedMemory(create=True, size=W * H * 3)
        self.image = np.ndarray((H, W, 3), dtype=np.uint8, buffer=self.shm.buf)
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, self.shm.name, W, H, fov, uptilt, device, threads), daemon=True)
        self.proc.start()
        self.busy = False

    def set_course(self, course):
        """Blocks until the renderer for this course is compiled (first time: up to a minute; later from the compile cache)."""
        self.conn.send(("course", course))
        self.request(course["start_pos"], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), None)
        return self.wait()

    def request(self, pos, quat, tag):
        self.conn.send(("frame", np.asarray(pos, dtype=np.float32), np.asarray(quat, dtype=np.float32), tag))
        self.busy = True

    def ready(self):
        """(tag, seconds spent drawing) once the requested frame is in self.image, else None."""
        if self.busy and self.conn.poll():
            self.busy = False
            return self.conn.recv()
        return None

    def wait(self):
        while True:
            r = self.ready()
            if r is not None:
                return r
            if not self.proc.is_alive():
                raise RuntimeError("the FPV render process died")
            time.sleep(0.001)

    def close(self):
        try:
            if self.busy:
                self.wait()
            self.conn.send(("quit",))
            self.proc.join(5)
        finally:
            del self.image
            self.shm.close()
            self.shm.unlink()
