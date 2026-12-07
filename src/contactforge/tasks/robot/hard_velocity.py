from contactforge.tasks.robot.hand import hand_joint_count

import mujoco
import numpy as np
import torch
import warp as wp


@wp.kernel
def project_fingers(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    warmstart: wp.array2d[float],
    limits: wp.array[float],
    lower: wp.array[float],
    upper: wp.array[float],
    dt: float,
    counts: wp.array2d[float],
    peaks: wp.array2d[float],
    deltas: wp.array2d[float],
    joint_counts: wp.array2d[float],
    joint_peaks: wp.array2d[float],
):
    world, finger = wp.tid()
    j = finger + 6
    value = qvel[world, j]
    limit = limits[finger]
    projected = wp.clamp(value, -limit, limit)
    delta = value - projected
    peaks[world, finger] = wp.max(peaks[world, finger], wp.abs(value) / limit)
    q = qpos[world, j] - dt * delta
    bounded = wp.clamp(q, lower[finger], upper[finger])
    outward = (bounded <= lower[finger] and projected < 0.0) or (
        bounded >= upper[finger] and projected > 0.0
    )
    hit = q != bounded or outward
    if delta != 0.0:
        counts[world, finger] = counts[world, finger] + 1.0
        deltas[world, finger] = deltas[world, finger] + wp.abs(delta)
    if hit:
        joint_counts[world, finger] = joint_counts[world, finger] + 1.0
        joint_peaks[world, finger] = wp.max(joint_peaks[world, finger], wp.abs(q - bounded))
    if outward:
        projected = 0.0
    if delta != 0.0 or hit:
        qpos[world, j] = bounded
        qvel[world, j] = projected
        warmstart[world, j] = 0.0


class HardVelocityProjector:
    def __init__(self, model, limits, worlds, device, hard_joint_limits=False):
        if model.opt.integrator not in (
            mujoco.mjtIntegrator.mjINT_EULER,
            mujoco.mjtIntegrator.mjINT_IMPLICIT,
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        ):
            raise ValueError("Hard speed projection requires Euler/implicit integration, not RK4")
        self.device = torch.device(device)
        n = hand_joint_count(model) - 6
        if limits is not None and (
            len(limits) != n or not (torch.isfinite(limits).all() and (limits > 0).all())
        ):
            raise ValueError("Finger speed limits must match the hinges and be finite and positive")
        self.limits = (
            torch.full((n,), torch.inf, device=self.device)
            if limits is None
            else limits.detach().clone().to(self.device)
        )
        self.dt, self.worlds = float(model.opt.timestep), worlds
        for j in range(6, 6 + n):
            if (
                model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
                or model.jnt_qposadr[j] != j
                or model.jnt_dofadr[j] != j
            ):
                raise ValueError("Expected scalar finger hinges following the six wrist DOFs")
        ranges = model.jnt_range[6 : 6 + n].copy()
        if hard_joint_limits and (
            not model.jnt_limited[6 : 6 + n].all()
            or not np.isfinite(ranges).all()
            or not (ranges[:, 0] < ranges[:, 1]).all()
        ):
            raise ValueError("Hard finger limits require finite, ordered model joint ranges")
        self.numpy_lower = ranges[:, 0].copy() if hard_joint_limits else np.full(n, -np.inf)
        self.numpy_upper = ranges[:, 1].copy() if hard_joint_limits else np.full(n, np.inf)
        self.lower = torch.tensor(self.numpy_lower, dtype=torch.float32, device=self.device)
        self.upper = torch.tensor(self.numpy_upper, dtype=torch.float32, device=self.device)
        self.counts = torch.zeros((worlds, n), device=self.device)
        self.peaks = torch.zeros_like(self.counts)
        self.deltas = torch.zeros_like(self.counts)
        self.joint_counts = torch.zeros_like(self.counts)
        self.joint_peaks = torch.zeros_like(self.counts)
        self.stats = (self.counts, self.peaks, self.deltas, self.joint_counts, self.joint_peaks)
        if self.device.type == "cpu":
            self.numpy_limits = self.limits.numpy().astype(np.float64)
        else:
            self.wp_limits = wp.from_torch(self.limits)
            self.wp_lower, self.wp_upper = wp.from_torch(self.lower), wp.from_torch(self.upper)
            self.wp_stats = [wp.from_torch(a) for a in self.stats]

    def clear(self):
        if self.device.type == "cuda":
            for array in self.wp_stats:
                array.zero_()
        else:
            for array in self.stats:
                array.zero_()

    def cpu_step(self, world, data):
        part = slice(6, 6 + len(self.limits))
        value = data.qvel[part].copy()
        projected = np.clip(value, -self.numpy_limits, self.numpy_limits)
        delta = value - projected
        q = data.qpos[part] - self.dt * delta
        bounded = np.clip(q, self.numpy_lower, self.numpy_upper)
        outward = ((bounded <= self.numpy_lower) & (projected < 0)) | (
            (bounded >= self.numpy_upper) & (projected > 0)
        )
        hit = (q != bounded) | outward
        data.qpos[part] = bounded
        data.qvel[part] = np.where(outward, 0, projected)
        data.qacc_warmstart[part][(delta != 0) | hit] = 0
        self.counts.numpy()[world] += delta != 0
        self.peaks.numpy()[world] = np.maximum(
            self.peaks.numpy()[world], abs(value) / self.numpy_limits
        )
        self.deltas.numpy()[world] += abs(delta)
        self.joint_counts.numpy()[world] += hit
        self.joint_peaks.numpy()[world] = np.maximum(
            self.joint_peaks.numpy()[world], abs(q - bounded)
        )

    def warp_step(self, data):
        wp.launch(
            project_fingers,
            dim=self.counts.shape,
            inputs=[
                data.qpos,
                data.qvel,
                data.qacc_warmstart,
                self.wp_limits,
                self.wp_lower,
                self.wp_upper,
                self.dt,
                *self.wp_stats,
            ],
        )

