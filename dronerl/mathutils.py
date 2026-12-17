"""Batched quaternion helpers. Quaternions are (w, x, y, z), Hamilton product, body->world.

Every function broadcasts over leading dimensions.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.cross(*torch.broadcast_tensors(a, b), dim=-1)


def quat_normalize(q: Tensor) -> Tensor:
    """Scale to unit norm (a zero quaternion stays zero rather than becoming NaN)."""
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product a*b: rotating by the result applies b first, then a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    """Rotate v by unit quaternion q (body -> world)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * _cross(u, v)
    return v + w * t + _cross(u, t)


def quat_rotate_inv(q: Tensor, v: Tensor) -> Tensor:
    """Rotate v by the inverse of unit quaternion q (world -> body)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * _cross(u, v)
    return v - w * t + _cross(u, t)


def quat_to_mat(q: Tensor) -> Tensor:
    """Rotation matrix (..., 3, 3) of a unit quaternion; columns are the body axes in world."""
    w, x, y, z = q.unbind(-1)
    x2, y2, z2 = 2 * x, 2 * y, 2 * z
    xx, yy, zz = x * x2, y * y2, z * z2
    xy, xz, yz = x * y2, x * z2, y * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    m = torch.stack(
        (1 - yy - zz, xy - wz, xz + wy, xy + wz, 1 - xx - zz, yz - wx, xz - wy, yz + wx, 1 - xx - yy),
        dim=-1,
    )
    return m.unflatten(-1, (3, 3))


def quat_from_euler(roll: Tensor, pitch: Tensor, yaw: Tensor) -> Tensor:
    """ZYX Euler angles: R = Rz(yaw) Ry(pitch) Rx(roll). In FLU, positive pitch is nose DOWN."""
    roll, pitch, yaw = torch.broadcast_tensors(roll, pitch, yaw)
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )
