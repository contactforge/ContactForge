from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import torch

from contactforge.utils.torch_ops import geometry_matmul
import torch.nn as nn
from contactforge.tasks.task_spec import State
from contactforge.tasks.contact.state import CONTACT_DIM
from contactforge.utils.geometry import invariant_features, so3_exp, so3_log, yaw_mat, mat_to_6d
from contactforge.tasks.robot.control import Control
from contactforge.tasks.robot.pose import (
    pose_deltas,
    root_rotation,
    root_angular_velocity,
    integrate_root,
    rotate,
)


def mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    act: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for hidden_dim in hidden:
        layers.append(nn.Linear(dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(act())
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class ContactFusion(nn.Module):
    def __init__(self, physical_dim, contact_dim, hidden_dim):
        super().__init__()
        self.physical_dim = physical_dim
        self.physical = nn.Sequential(nn.Linear(physical_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.contact = nn.Sequential(nn.Linear(contact_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.act = nn.SiLU()

    def forward(self, x):
        physical = self.physical(x[..., : self.physical_dim])
        contact = self.contact(x[..., self.physical_dim :])
        return self.act((physical + contact) * (2**-0.5))


class DynamicsHeads(nn.Module):
    def __init__(self, hidden_dim, physical_dim, contact_dim):
        super().__init__()
        self.physical = nn.Linear(hidden_dim, physical_dim)
        self.contact = nn.Linear(hidden_dim, contact_dim)
        for head in (self.physical, self.contact):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        return torch.cat((self.physical(x), self.contact(x)), -1)


def contact_mlp(physical_in, contact_dim, hidden, physical_out):
    layers = [ContactFusion(physical_in, contact_dim, hidden[0])]
    for previous, width in zip(hidden, hidden[1:]):
        layers.extend((nn.Linear(previous, width), nn.LayerNorm(width), nn.SiLU()))
    layers.append(DynamicsHeads(hidden[-1], physical_out, contact_dim))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(
        self, dim: int, max_count: float | None = 2e8, eps: float = 1e-2, fixed_tail_dim: int = 0
    ):
        super().__init__()
        self.fixed_tail_dim = fixed_tail_dim
        dim -= fixed_tail_dim
        self.mean: torch.Tensor
        self.var: torch.Tensor
        self.count: torch.Tensor
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if self.fixed_tail_dim:
            x = x[..., : -self.fixed_tail_dim]
        batch_count = x.shape[0]
        batch_var, batch_mean = torch.var_mean(x, dim=0, unbiased=False)
        self.update_moments(batch_mean, batch_var, batch_count)

    @torch.no_grad()
    def update_moments(self, batch_mean, batch_var, batch_count):
        batch_count = torch.as_tensor(batch_count, dtype=self.count.dtype, device=self.count.device)
        active = batch_count > 0
        if self.max_count is not None:
            active = active & (self.count < self.max_count)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        mean = self.mean + delta * batch_count / total.clamp_min(1)
        var = (
            self.var * self.count
            + batch_var * batch_count
            + delta.square() * self.count * batch_count / total.clamp_min(1)
        ) / total.clamp_min(1)
        self.mean.copy_(torch.where(active, mean, self.mean))
        self.var.copy_(torch.where(active, var, self.var))
        self.count.copy_(torch.where(active, total, self.count))

    @torch.no_grad()
    def update_masked(self, x, valid):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.fixed_tail_dim:
            x = x[..., : -self.fixed_tail_dim]
        weights = valid.reshape(-1, 1).to(x.dtype)
        count = valid.to(torch.int64).sum()
        first = valid.reshape(-1).to(torch.int64).argmax().view(1, 1)
        origin = x.gather(0, first.expand(1, x.shape[-1]))[0]
        centered = torch.where(weights.bool(), x - origin, 0.0)
        mean = origin + centered.sum(0) / count.clamp_min(1)
        var = torch.where(weights.bool(), (x - mean).square(), 0.0).sum(0) / count.clamp_min(1)
        self.update_moments(mean, var, count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fixed_tail_dim:
            normalized = (x[..., : -self.fixed_tail_dim] - self.mean) / torch.sqrt(
                self.var + self.eps**2
            )
            return torch.cat((normalized, x[..., -self.fixed_tail_dim :]), -1)
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


def configure_normalization(module, eps, max_count, *, integer_count=False):
    for layer in module.modules():
        if isinstance(layer, RunningNorm):
            layer.eps, layer.max_count = eps, max_count
            if integer_count:
                layer.count = layer.count.to(torch.int64)


AMP_DTYPE: torch.dtype | None = None


@contextmanager
def frozen_linear_weights(net: nn.Module, dtype: torch.dtype | None):
    originals = []
    try:
        if dtype is not None:
            output_layers = set(net[-1].modules()) if dtype == torch.float16 else set()
            for layer in net.modules():
                if layer in output_layers:
                    continue
                if not isinstance(layer, nn.Linear):
                    continue
                for name in ("weight", "bias"):
                    parameter = getattr(layer, name)
                    if parameter is None:
                        continue
                    if parameter.requires_grad:
                        raise ValueError("Shared low-precision weights require a frozen network")
                    originals.append((layer, name, parameter))
                    setattr(layer, name, nn.Parameter(parameter.to(dtype), requires_grad=False))

        yield
    finally:
        for layer, name, parameter in originals:
            setattr(layer, name, parameter)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    device_type = x.device.type
    if device_type not in ("cuda", "mps"):
        return net(x)
    if AMP_DTYPE == torch.float16:
        with torch.autocast(device_type, dtype=AMP_DTYPE):
            for layer in list(net.children())[:-1]:
                x = layer(x)
        with torch.autocast(device_type, enabled=False):
            return net[-1](x.float())
    with torch.autocast(device_type, dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        num_joints: int = 29,
        context_dim: int = 33,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.context_dim = context_dim
        self.in_dim = 13 + 3 * num_joints + context_dim + CONTACT_DIM
        self.out_dim = 12 + 2 * num_joints + CONTACT_DIM
        self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
        output = self.net[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim - CONTACT_DIM, eps=1e-4)

    def inputs(
        self, state: State, action: torch.Tensor, normalized_context: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat((invariant_features(state), action, normalized_context), -1)

    @staticmethod
    def targets(state: State, next_state: State) -> torch.Tensor:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state[:6]
        next_position, next_rotation, next_lin_vel, next_ang_vel, next_joint_pos, next_joint_vel = (
            next_state[:6]
        )
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                (
                    geometry_matmul(
                        heading.transpose(-1, -2), (next_position - position).unsqueeze(-1)
                    )
                ).squeeze(-1),
                so3_log(geometry_matmul(rotation_t, next_rotation)),
                (geometry_matmul(rotation_t, (next_lin_vel - lin_vel).unsqueeze(-1))).squeeze(-1),
                (geometry_matmul(rotation_t, (next_ang_vel - ang_vel).unsqueeze(-1))).squeeze(-1),
                next_joint_pos - joint_pos,
                next_joint_vel - joint_vel,
            ),
            -1,
        )

    def step(
        self,
        state: State,
        action: torch.Tensor,
        normalized_context: torch.Tensor,
        return_contact_logits=False,
    ) -> State:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state[:6]
        prediction = run_mlp(
            self.net,
            self.in_norm(self.inputs(state, action, normalized_context)),
        )
        logits = prediction[..., -CONTACT_DIM:]
        increment = prediction[..., :-CONTACT_DIM] * self.out_norm.std() + self.out_norm.mean
        heading = yaw_mat(rotation)
        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel = increment.split(
            (3, 3, 3, 3, self.num_joints, self.num_joints), -1
        )
        next_position = position + (geometry_matmul(heading, d_position.unsqueeze(-1))).squeeze(-1)
        next_rotation = geometry_matmul(rotation, so3_exp(d_rotation))
        next_lin_vel = lin_vel + (geometry_matmul(rotation, d_lin_vel.unsqueeze(-1))).squeeze(-1)
        next_ang_vel = ang_vel + (geometry_matmul(rotation, d_ang_vel.unsqueeze(-1))).squeeze(-1)
        result = (
            next_position,
            next_rotation,
            next_lin_vel,
            next_ang_vel,
            joint_pos + d_joint_pos,
            joint_vel + d_joint_vel,
            torch.sigmoid(logits),
        )
        return (result, logits) if return_contact_logits else result

    @staticmethod
    def state_error(predicted_state: State, state: State) -> torch.Tensor:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state[:6]
        (
            predicted_position,
            predicted_rotation,
            predicted_lin_vel,
            predicted_ang_vel,
            predicted_joint_pos,
            predicted_joint_vel,
        ) = predicted_state[:6]
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                (
                    geometry_matmul(
                        heading.transpose(-1, -2), (predicted_position - position).unsqueeze(-1)
                    )
                ).squeeze(-1),
                so3_log(geometry_matmul(rotation_t, predicted_rotation)),
                (geometry_matmul(rotation_t, (predicted_lin_vel - lin_vel).unsqueeze(-1))).squeeze(
                    -1
                ),
                (geometry_matmul(rotation_t, (predicted_ang_vel - ang_vel).unsqueeze(-1))).squeeze(
                    -1
                ),
                predicted_joint_pos - joint_pos,
                predicted_joint_vel - joint_vel,
            ),
            -1,
        )


def make_policy(mdp, cfg):
    from contactforge.joint_policy import JointPolicy

    if cfg.policy_kind != 'joint':
        raise ValueError('ContactForge uses JointPolicy; MLP policy checkpoints are not supported')
    return JointPolicy(
        mdp.obs_dim,
        mdp.goal_frame_dim,
        mdp.num_actions,
        cfg.hist,
        cfg.goal_frames,
        cfg.joint_dim,
        cfg.joint_heads,
        cfg.joint_hidden,
    )


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int] = (256, 128), fixed_tail_dim: int = 0):
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim, fixed_tail_dim=fixed_tail_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


__all__ = ["AMP_DTYPE", "Critic", "RunningNorm", "WorldModel", "run_mlp"]


class PenWorldModel(WorldModel):
    def __init__(
        self,
        control: Control,
        hidden=(2048, 2048, 2048),
        num_joints=None,
        velocity_limits=None,
        control_dt=1 / 400,
        joint_bounds=None,
        context_dim=5,
        floor_position=(0.0, 0.0, 0.0),
        floor_normal=(0.0, 0.0, 1.0),
        gravity=(0.0, 0.0, -9.81),
        reference_contact=False,
        signed_contact=False,
        relative_reference=False,
        relative_pose=False,
        contact_dim=CONTACT_DIM,
        distance_contact=False,
        distance_scale_m=0.005,
    ):
        nn.Module.__init__(self)
        self.num_joints = len(control.default_q) if num_joints is None else num_joints
        self.contact_dim = contact_dim
        self.distance_contact = distance_contact
        self.distance_scale_m = distance_scale_m
        self.context_dim = context_dim
        self.reference_contact = reference_contact
        self.signed_contact = signed_contact
        self.relative_reference = relative_reference
        self.relative_pose = relative_pose

        self.physical_in_dim = 16 + 2 * self.num_joints + len(control.default_q) + context_dim
        self.in_dim = self.physical_in_dim + (1 if distance_contact else 2) * self.contact_dim
        for name, value in (
            ('floor_position', floor_position),
            ('floor_normal', floor_normal),
            ('gravity', gravity),
        ):
            self.register_buffer(
                name, torch.as_tensor(value, dtype=torch.float32).detach().clone(), persistent=False
            )
        self.out_dim = 12 + 2 * self.num_joints + self.contact_dim
        self.control = control

        self.register_buffer(
            "finger_velocity_limits",
            None if velocity_limits is None else velocity_limits.detach().clone(),
            persistent=False,
        )
        for name, bound in zip(
            ("finger_lower", "finger_upper"), (None, None) if joint_bounds is None else joint_bounds
        ):
            self.register_buffer(
                name, None if bound is None else bound.detach().clone(), persistent=False
            )
        self.control_dt = control_dt
        if distance_contact:
            self.net = contact_mlp(
                self.physical_in_dim, contact_dim, hidden, self.out_dim - contact_dim
            )
        else:
            self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim - self.contact_dim, eps=1e-4)

    def inputs(self, state, action, normalized_context):
        p, r, v, w, q, qd = state[:6]
        inverse = root_rotation(q[..., 3:6]).transpose(-1, -2)
        wrist_velocity = qd[..., :3]
        wrist_omega = root_angular_velocity(q[..., 3:6], qd[..., 3:6])

        object_state = torch.cat(
            (
                rotate(inverse, p - q[..., :3]),
                mat_to_6d(geometry_matmul(inverse, r)),
                rotate(inverse, v - wrist_velocity),
                rotate(inverse, w - wrist_omega),
            ),
            -1,
        )
        hand_state = torch.cat(
            (
                q[..., 6:],
                rotate(inverse, wrist_velocity),
                rotate(inverse, wrist_omega),
                qd[..., 6:],
            ),
            -1,
        )

        height = ((q[..., :3] - self.floor_position) * self.floor_normal).sum(-1, keepdim=True)
        scene = torch.cat(
            (height, rotate(inverse, self.floor_normal), rotate(inverse, self.gravity)), -1
        )
        action = self.control.effective_action(action)
        target = self.control.default_q[:6] + self.control.action_scale[:6] * action[..., :6]
        local_action = torch.cat(
            (
                rotate(inverse, target[..., :3] - q[..., :3]),
                so3_log(geometry_matmul(inverse, root_rotation(target[..., 3:6]))),
            ),
            -1,
        )
        action = torch.cat((local_action / self.control.action_scale[:6], action[..., 6:]), -1)
        contact = (
            (state[6] / self.distance_scale_m,)
            if self.distance_contact
            else (state[6], (1 - state[6]).clamp(0, 1))
        )
        return torch.cat(
            (object_state, hand_state, scene, action, normalized_context, *contact), -1
        )

    @staticmethod
    def legacy_targets(state, next_state):
        p, r, v, w, q, qd = state[:6]
        pn, rn, vn, wn, qn, qdn = next_state[:6]
        return torch.cat(
            (
                pn - p,
                so3_log(geometry_matmul(r.transpose(-1, -2), rn)),
                vn - v,
                wn - w,
                qn - q,
                qdn - qd,
            ),
            -1,
        )

    def targets(self, state, next_state):
        return (
            pose_deltas(state, next_state)
            if self.relative_pose
            else self.legacy_targets(state, next_state)
        )

    def state_error(self, predicted_state, state):
        return self.targets(state, predicted_state)

    def step(self, state, action, normalized_context, return_contact_logits=False):
        prediction = run_mlp(self.net, self.in_norm(self.inputs(state, action, normalized_context)))
        logits = prediction[..., -self.contact_dim :]
        if self.distance_contact:
            logits = state[6] + self.distance_scale_m * logits
        delta = prediction[..., : -self.contact_dim] * self.out_norm.std() + self.out_norm.mean
        result = self.integrate(state, delta, logits, normalized_context)
        return (result, logits) if return_contact_logits else result

    def integrate(self, state, delta, logits, normalized_context):
        dp, dr, dv, dw, dq, dqd = delta.split((3, 3, 3, 3, self.num_joints, self.num_joints), -1)
        p, r, v, w, q, qd = state[:6]
        next_q, next_qd = q + dq, qd + dqd
        if self.relative_pose:
            rotation = root_rotation(q[..., 3:6])
            dp, dv, dw = rotate(rotation, dp), rotate(rotation, dv), rotate(rotation, dw)
            next_q, next_qd = integrate_root(q, qd, dq, dqd)
        if self.finger_velocity_limits is not None:
            limits = self.finger_velocity_limits
            finger_delta = dq[..., 6:].clamp(-limits * self.control_dt, limits * self.control_dt)
            next_q = torch.cat((next_q[..., :6], q[..., 6:] + finger_delta), -1)
            next_qd = torch.cat((next_qd[..., :6], next_qd[..., 6:].clamp(-limits, limits)), -1)
        if self.finger_lower is not None:
            fq = next_q[..., 6:].clamp(self.finger_lower, self.finger_upper)
            fv = next_qd[..., 6:]
            outward = ((fq <= self.finger_lower) & (fv < 0)) | (
                (fq >= self.finger_upper) & (fv > 0)
            )
            next_q = torch.cat((next_q[..., :6], fq), -1)
            next_qd = torch.cat((next_qd[..., :6], torch.where(outward, 0.0, fv)), -1)
        contact = (
            logits
            if self.distance_contact
            else logits.clamp(-1.0, 1.0)
            if self.signed_contact
            else torch.sigmoid(logits)
        )
        result = (p + dp, geometry_matmul(r, so3_exp(dr)), v + dv, w + dw, next_q, next_qd, contact)
        return result
