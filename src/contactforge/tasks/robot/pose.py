import math

import torch

from contactforge.utils.torch_ops import geometry_matmul

from contactforge.utils.geometry import so3_exp, so3_log


def rotate(rotation, vector):
    return (geometry_matmul(rotation, vector[..., None])).squeeze(-1)


def root_rotation(angles):
    x, y, z = angles.unbind(-1)
    sx, sy, sz = x.sin(), y.sin(), z.sin()
    cx, cy, cz = x.cos(), y.cos(), z.cos()
    return torch.stack(
        (
            cy * cz,
            -cy * sz,
            sy,
            cx * sz + sx * sy * cz,
            cx * cz - sx * sy * sz,
            -sx * cy,
            sx * sz - cx * sy * cz,
            sx * cz + cx * sy * sz,
            cx * cy,
        ),
        -1,
    ).reshape(angles.shape[:-1] + (3, 3))


def root_angles(rotation, near):
    def atan2(y, x):
        x = torch.where(x.square() + y.square() < 1e-12, torch.full_like(x, 1e-6), x)
        return torch.atan2(y, x)

    cy2 = rotation[..., 0, 0].square() + rotation[..., 0, 1].square()
    y = atan2(rotation[..., 0, 2], cy2.clamp_min(1e-12).sqrt())
    x = atan2(-rotation[..., 1, 2], rotation[..., 2, 2])
    z = atan2(-rotation[..., 0, 1], rotation[..., 0, 0])
    singular = cy2 < 1e-12
    x = torch.where(singular, near[..., 0], x)
    z = torch.where(
        singular,
        atan2(rotation[..., 1, 0], rotation[..., 1, 1]) - rotation[..., 0, 2].sign() * x,
        z,
    )
    first = torch.stack((x, y, z), -1)
    second = torch.stack((x + math.pi, math.pi - y, z + math.pi), -1)

    def unwrap(value):
        return value + 2 * math.pi * torch.round((near - value) / (2 * math.pi))

    first, second = unwrap(first), unwrap(second)
    use_second = (second - near).square().sum(-1) < (first - near).square().sum(-1)
    return torch.where(use_second[..., None], second, first)


def root_angular_velocity(angles, rates):
    x, y = angles[..., 0], angles[..., 1]
    xd, yd, zd = rates.unbind(-1)
    return torch.stack(
        (
            xd + y.sin() * zd,
            x.cos() * yd - x.sin() * y.cos() * zd,
            x.sin() * yd + x.cos() * y.cos() * zd,
        ),
        -1,
    )


def root_angular_rates(angles, velocity):
    x, y = angles[..., 0], angles[..., 1]
    wx, wy, wz = velocity.unbind(-1)
    cy = y.cos()
    denominator = torch.where(cy >= 0, cy.clamp_min(1e-6), cy.clamp_max(-1e-6))
    zd = (-x.sin() * wy + x.cos() * wz) / denominator
    yd = x.cos() * wy + x.sin() * wz
    return torch.stack((wx - y.sin() * zd, yd, zd), -1)


def pose_state(state, origin, rotation):
    p, r, v, w, q, qd, contact = state
    inverse = rotation.transpose(-1, -2)
    local_q = torch.cat(
        (
            rotate(inverse, q[..., :3] - origin),
            so3_log(geometry_matmul(inverse, root_rotation(q[..., 3:6]))),
            q[..., 6:],
        ),
        -1,
    )
    local_qd = torch.cat(
        (
            rotate(inverse, qd[..., :3]),
            rotate(inverse, root_angular_velocity(q[..., 3:6], qd[..., 3:6])),
            qd[..., 6:],
        ),
        -1,
    )
    return (
        rotate(inverse, p - origin),
        geometry_matmul(inverse, r),
        rotate(inverse, v),
        rotate(inverse, w),
        local_q,
        local_qd,
        contact,
    )


def pose_deltas(state, next_state):
    p, r, v, w, q, qd = state[:6]
    pn, rn, vn, wn, qn, qdn = next_state[:6]
    rotation = root_rotation(q[..., 3:6])
    inverse = rotation.transpose(-1, -2)
    dq = torch.cat(
        (
            rotate(inverse, qn[..., :3] - q[..., :3]),
            so3_log(geometry_matmul(inverse, root_rotation(qn[..., 3:6]))),
            qn[..., 6:] - q[..., 6:],
        ),
        -1,
    )
    dw = root_angular_velocity(qn[..., 3:6], qdn[..., 3:6]) - root_angular_velocity(
        q[..., 3:6], qd[..., 3:6]
    )
    dqd = torch.cat(
        (
            rotate(inverse, qdn[..., :3] - qd[..., :3]),
            rotate(inverse, dw),
            qdn[..., 6:] - qd[..., 6:],
        ),
        -1,
    )
    return torch.cat(
        (
            rotate(inverse, pn - p),
            so3_log(geometry_matmul(r.transpose(-1, -2), rn)),
            rotate(inverse, vn - v),
            rotate(inverse, wn - w),
            dq,
            dqd,
        ),
        -1,
    )


def integrate_root(q, qd, dq, dqd):
    rotation = root_rotation(q[..., 3:6])
    angles = root_angles(geometry_matmul(rotation, so3_exp(dq[..., 3:6])), q[..., 3:6])
    omega = root_angular_velocity(q[..., 3:6], qd[..., 3:6]) + rotate(rotation, dqd[..., 3:6])
    next_q = torch.cat(
        (q[..., :3] + rotate(rotation, dq[..., :3]), angles, q[..., 6:] + dq[..., 6:]), -1
    )
    next_qd = torch.cat(
        (
            qd[..., :3] + rotate(rotation, dqd[..., :3]),
            root_angular_rates(angles, omega),
            qd[..., 6:] + dqd[..., 6:],
        ),
        -1,
    )
    return next_q, next_qd
