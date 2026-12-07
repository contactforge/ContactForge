from __future__ import annotations

from contactforge.tasks.robot.hand import hand_joint_count

import mujoco
import torch

from contactforge.utils.torch_ops import geometry_matmul
from torch import nn

from contactforge.utils.geometry import quat_to_mat, so3_exp


class HandKinematics(nn.Module):
    def __init__(self, model: mujoco.MjModel, hand):
        super().__init__()
        self.parents = model.body_parentid.tolist()
        self.wrist_id = model.body(hand.values["wrist_body"]).id
        self.object_id = model.body(hand.values["object_body"]).id
        self.joints = {}
        n = hand_joint_count(model)
        for j in range(n):
            body = int(model.jnt_bodyid[j])
            self.joints.setdefault(body, []).append(j)
        self.slides = (model.jnt_type[:n] == mujoco.mjtJoint.mjJNT_SLIDE).tolist()
        for name, value in (
            ("body_pos", model.body_pos),
            ("axis", model.jnt_axis[:n]),
            ("pivot", model.jnt_pos[:n]),
            ("q0", model.qpos0[:n]),
        ):
            self.register_buffer(name, torch.tensor(value.copy(), dtype=torch.float32))
        self.register_buffer(
            "body_rot", quat_to_mat(torch.tensor(model.body_quat.copy(), dtype=torch.float32))
        )

    def forward(self, q: torch.Tensor, wrist_only: bool = False, qd: torch.Tensor | None = None):
        shape = q.shape[:-1]
        positions = [q.new_zeros(*shape, 3)]
        rotations = [torch.eye(3, device=q.device, dtype=q.dtype).expand(*shape, 3, 3)]
        if qd is not None:
            velocities = [q.new_zeros(*shape, 3)]
            angular_velocities = [q.new_zeros(*shape, 3)]
        stop = self.wrist_id + 1 if wrist_only else self.object_id
        for body in range(1, stop):
            parent = self.parents[body]
            rp, pp = rotations[parent], positions[parent]
            rb = geometry_matmul(rp, self.body_rot[body])
            pb = pp + (geometry_matmul(rp, self.body_pos[body, :, None])).squeeze(-1)
            if qd is not None:
                wb = angular_velocities[parent]
                vb = velocities[parent] + torch.linalg.cross(wb, pb - pp)
            for j in self.joints.get(body, []):
                value = q[..., j] - self.q0[j]
                axis = (geometry_matmul(rb, self.axis[j, :, None])).squeeze(-1)
                if self.slides[j]:
                    displacement = axis * value[..., None]
                    pb = pb + displacement
                    if qd is not None:
                        vb = vb + torch.linalg.cross(wb, displacement) + axis * qd[..., j, None]
                else:
                    pivot = pb + (geometry_matmul(rb, self.pivot[j, :, None])).squeeze(-1)
                    if qd is not None:
                        pivot_velocity = vb + torch.linalg.cross(wb, pivot - pb)
                        wb = wb + axis * qd[..., j, None]
                    rb = geometry_matmul(rb, so3_exp(self.axis[j] * value[..., None]))
                    pb = pivot - (geometry_matmul(rb, self.pivot[j, :, None])).squeeze(-1)
                    if qd is not None:
                        vb = pivot_velocity + torch.linalg.cross(wb, pb - pivot)
            positions.append(pb)
            rotations.append(rb)
            if qd is not None:
                velocities.append(vb)
                angular_velocities.append(wb)
        if wrist_only:
            if qd is not None:
                return (
                    positions[self.wrist_id],
                    rotations[self.wrist_id],
                    velocities[self.wrist_id],
                    angular_velocities[self.wrist_id],
                )
            return positions[self.wrist_id], rotations[self.wrist_id]
        if qd is not None:
            return (
                torch.stack(positions, -2),
                torch.stack(rotations, -3),
                torch.stack(velocities, -2),
                torch.stack(angular_velocities, -2),
            )
        return torch.stack(positions, -2), torch.stack(rotations, -3)
