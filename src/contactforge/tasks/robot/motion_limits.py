from contactforge.tasks.robot.hand import hand_joint_count

import numpy as np
import torch
from torch import nn


class HandMotionLimits(nn.Module):
    def __init__(self, model, cfg, dt, specification, control_map=None):
        super().__init__()
        self.dt = dt
        self.num_joints = hand_joint_count(model)
        self.names = [model.joint(i).name for i in range(6, self.num_joints)]
        source, joints = specification['source'], specification['joints']
        self.acceleration_enabled = (
            cfg.hand_acceleration_limit is not None or cfg.hand_acceleration_time is not None
        )
        velocity, acceleration, entries = [], [], []
        if not 0 < cfg.hand_velocity_scale <= 1:
            raise ValueError("hand_velocity_scale must be in (0, 1]")
        for index, name in enumerate(self.names, 6):
            limits = joints[name]
            v = float(limits["velocity"]) * cfg.hand_velocity_scale
            if not self.acceleration_enabled:
                a, origin = None, "disabled"
            elif "acceleration" in limits:
                a, origin = float(limits["acceleration"]), "URDF"
            elif cfg.hand_acceleration_time is not None and cfg.hand_acceleration_time > 0:
                a, origin = (
                    v / cfg.hand_acceleration_time,
                    "experimental velocity / ramp time; NOT manufacturer specification",
                )
            else:
                a, origin = (
                    cfg.hand_acceleration_limit,
                    "configured experimental default; NOT manufacturer specification",
                )
            if (
                not np.isfinite(v)
                or v <= 0
                or (self.acceleration_enabled and (a is None or not np.isfinite(a) or a <= 0))
            ):
                raise ValueError(
                    f"{name}: velocity and acceleration limits must be finite and positive"
                )
            velocity.append(v)
            acceleration.append(a if self.acceleration_enabled else 0.0)
            entries.append(
                dict(
                    name=name,
                    velocity_urdf=float(limits["velocity"]),
                    velocity_limit=v,
                    acceleration_limit=a,
                    acceleration_source=origin,
                    effort=float(limits["effort"]) if "effort" in limits else None,
                    lower=float(model.jnt_range[index, 0]),
                    upper=float(model.jnt_range[index, 1]),
                )
            )
        self.register_buffer("velocity", torch.tensor(velocity, dtype=torch.float32))
        self.register_buffer("acceleration", torch.tensor(acceleration, dtype=torch.float32))
        if control_map is None:
            control_map = np.eye(self.num_joints)
        mapping = torch.as_tensor(control_map, dtype=torch.float32)
        self.register_buffer("control_map", mapping)
        self.register_buffer("command_velocity", mapping[6:, 6:].abs() @ self.velocity)
        self.register_buffer("command_acceleration", mapping[6:, 6:].abs() @ self.acceleration)
        self.hard_velocity_limits = cfg.hard_velocity_limits
        self.w_velocity = 0.0 if self.hard_velocity_limits else cfg.w_hand_velocity
        self.w_acceleration = cfg.w_hand_acceleration if self.acceleration_enabled else 0.0
        self.metadata = dict(
            source=source,
            velocity_scale=cfg.hand_velocity_scale,
            hard_joint_limits=cfg.hard_joint_limits,
            joint_position_enforcement=(
                "full model/URDF finger ranges at reset, each physical substep, and world-model step; "
                "outward boundary velocity zeroed; reference tracking unchanged"
                if cfg.hard_joint_limits
                else "MuJoCo soft joint stops and reward penalties"
            ),
            acceleration_enabled=self.acceleration_enabled,
            acceleration_ramp_seconds=cfg.hand_acceleration_time,
            acceleration_default=cfg.hand_acceleration_limit,
            units=dict(position="rad", velocity="rad/s", acceleration="rad/s^2", effort="N m"),
            joints=entries,
            scope=f"{len(self.names)} finger joints; floating base is not a hardware arm",
            enforcement=(
                "hard command and physical-substep finger velocity; no velocity reward penalty"
                if self.hard_velocity_limits
                else "hard command position/velocity/acceleration; physical velocity/acceleration penalties"
                if self.acceleration_enabled
                else "hard command position/velocity; physical velocity penalty; no acceleration limit or penalty"
            ),
            penalty_reduction="sum over joints",
            penalty_weights=dict(velocity=self.w_velocity, acceleration=self.w_acceleration),
            command_velocity=self.command_velocity.tolist(),
            command_acceleration=self.command_acceleration.tolist()
            if self.acceleration_enabled
            else None,
            command_space="actuator lengths; fixed tendon bounds sum absolute joint contributions, not independent joint commands",
            jerk_limit=None,
            reset="finger velocity clipped at initialization",
            hard_velocity_limits=self.hard_velocity_limits,
            physical_velocity_enforcement=(
                "finger qvel and integrated displacement projected after every physics substep; "
                "additional numerical braking impulse, separate from motor torque"
                if self.hard_velocity_limits
                else "reward penalty only"
            ),
        )

    def _stopping_velocity(self, distance):
        distance = distance.clamp(min=0)
        dv = (
            0.9 * self.command_acceleration * self.dt
        )
        count = torch.ceil((torch.sqrt(1 + 8 * distance / (dv * self.dt)) - 1) / 2).clamp(min=1)
        return distance / (count * self.dt) + dv * (count - 1) / 2

    def project(self, requested, previous, previous_previous, lower, upper):
        q = previous[..., 6:]
        want = (requested[..., 6:] - q) / self.dt
        if self.acceleration_enabled:
            velocity = (q - previous_previous[..., 6:]) / self.dt
            vlow = torch.maximum(-self.command_velocity, -self._stopping_velocity(q - lower[6:]))
            vhigh = torch.minimum(self.command_velocity, self._stopping_velocity(upper[6:] - q))
            low = torch.maximum(vlow, velocity - self.command_acceleration * self.dt)
            high = torch.minimum(vhigh, velocity + self.command_acceleration * self.dt)
        else:
            low, high = -self.command_velocity, self.command_velocity
        new_velocity = torch.maximum(low, torch.minimum(high, want))
        target = (q + new_velocity * self.dt).clamp(lower[6:], upper[6:])
        return torch.cat((requested[..., :6], target), -1)

    def ratios(self, state, previous_state, dt=None):
        velocity = state[5][..., 6:]
        if self.acceleration_enabled:
            acceleration = (velocity - previous_state[5][..., 6:]) / (dt or self.dt)
            acceleration_ratio = acceleration.abs() / self.acceleration
        else:
            acceleration_ratio = torch.zeros_like(velocity)
        return velocity.abs() / self.velocity, acceleration_ratio

    def terms(self, state, previous_state, dt=None):
        velocity, acceleration = self.ratios(state, previous_state, dt)
        return {
            "hand_velocity_limit": self.w_velocity * torch.relu(velocity - 1).square().sum(-1),
            "hand_acceleration_limit": self.w_acceleration
            * torch.relu(acceleration - 1).square().sum(-1),
        }


    def audit_reference(self, qpos, qvel):
        q = qpos[:, 6 : self.num_joints]
        v = qvel[:, 6 : self.num_joints]
        lower = torch.tensor([j["lower"] for j in self.metadata["joints"]], device=q.device)
        upper = torch.tensor([j["upper"] for j in self.metadata["joints"]], device=q.device)
        excess = torch.relu(lower - q) + torch.relu(q - upper)
        report = {
            "position": {
                "max_excess_rad": float(excess.max()),
                "any_joint_exceed_fraction": float((excess > 1e-6).any(-1).float().mean()),
                "reference_modified": False,
            }
        }
        checks = [
            ("stored_velocity", v, self.velocity),
            ("position_difference_velocity", torch.diff(q, dim=0) / self.dt, self.velocity),
        ]
        if self.acceleration_enabled:
            checks.append(
                (
                    "velocity_difference_acceleration",
                    torch.diff(v, dim=0) / self.dt,
                    self.acceleration,
                )
            )
        for name, values, limit in checks:
            ratios = values.abs() / limit
            report[name] = dict(
                max_ratio=float(ratios.max()),
                any_joint_exceed_fraction=float((ratios > 1).any(-1).float().mean()),
            )
        return report
