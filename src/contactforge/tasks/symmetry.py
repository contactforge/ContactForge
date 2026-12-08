import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn


class AxialSymmetry(nn.Module):
    def __init__(self, path, device="cpu"):
        super().__init__()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Missing object symmetry: {self.path}. Supply the capture's symmetries.json "
                "and prepare a new data package; no axis is assumed."
            )
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.definition = json.loads(raw)
        spec = self.definition
        if not isinstance(spec, dict):
            raise ValueError(f'Expected an object symmetry definition: {self.path}')
        self.discrete_only = 'continuous' not in spec

        def unit(value, label):
            vector = np.asarray(value, dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{label} must contain three finite numbers")
            length = np.linalg.norm(vector)
            if length < 1e-10:
                raise ValueError(f"{label} must be nonzero")
            return vector / length

        continuous = spec.get('continuous', {})
        self.spherical = continuous.get('type') == 'SO3' or continuous.get('axis') == 'all'
        axis = (
            np.array([0.0, 0.0, 1.0])
            if self.spherical or self.discrete_only
            else unit(continuous.get('axis'), 'continuous.axis')
        )
        discrete = spec.get("discrete", [])
        if not isinstance(discrete, list):
            raise ValueError("discrete must be a list")
        unoriented = False
        rotations = [np.eye(3)]
        for item in discrete:
            if not isinstance(item, dict):
                raise ValueError("Each discrete symmetry must be an object")
            direction = unit(item.get("axis"), "discrete.axis")
            angles = np.asarray(item.get("angles_deg"), dtype=float)
            if angles.ndim != 1 or not np.isfinite(angles).all():
                raise ValueError("angles_deg must be a list of finite angles")
            for angle in angles:
                rotation = Rotation.from_rotvec(direction * np.deg2rad(angle)).as_matrix()
                if self.discrete_only:
                    if not any(
                        np.allclose(rotation, saved, atol=1e-7, rtol=0) for saved in rotations
                    ):
                        rotations.append(rotation)
                    continue
                transformed = rotation @ axis
                projection = np.dot(axis, transformed)
                if not np.isclose(abs(projection), 1, atol=1e-7, rtol=0):
                    raise ValueError("Discrete symmetry must preserve or reverse continuous.axis")
                unoriented = unoriented or projection < 0
        self.unoriented = bool(unoriented)
        legacy = spec.get("legacy_checkpoint_compatible", False)
        if not isinstance(legacy, bool):
            raise ValueError("legacy_checkpoint_compatible must be boolean")
        self.legacy_checkpoint_compatible = legacy
        self.register_buffer("axis", torch.tensor(axis, dtype=torch.float32, device=device))

        self.contract = {"version": 1, "axis": axis.tolist(), "unoriented": self.unoriented}
        if self.spherical:
            self.contract = {"version": 1, "continuous": "SO3"}
        if self.discrete_only:
            generators = rotations[1:].copy()
            for rotation in rotations:
                for generator in generators:
                    candidate = rotation @ generator
                    if not any(
                        np.allclose(candidate, saved, atol=1e-7, rtol=0) for saved in rotations
                    ):
                        if len(rotations) >= 128:
                            raise ValueError(
                                'Discrete rotations must generate a finite symmetry group (at most 128)'
                            )
                        rotations.append(candidate)
            matrices = np.round(np.asarray(rotations), 8)
            matrices[abs(matrices) < 1e-8] = 0
            self.register_buffer(
                'rotations', torch.tensor(matrices, dtype=torch.float32, device=device)
            )
            self.contract = {'version': 1, 'discrete_rotations': matrices.tolist()}

    def align_rotation(self, rotation, reference_rotation):
        candidates = reference_rotation[..., None, :, :] @ self.rotations.to(rotation)
        scores = (rotation[..., None, :, :] * candidates).sum((-1, -2))
        index = scores.argmax(-1)[..., None, None, None].expand(*scores.shape[:-1], 1, 3, 3)
        return candidates.gather(-3, index).squeeze(-3)

    def world_axis(self, rotation):
        if self.spherical:
            return self.axis.to(dtype=rotation.dtype).expand(*rotation.shape[:-2], 3)
        return (rotation @ self.axis.to(dtype=rotation.dtype)[..., None]).squeeze(-1)

    def sign(self, anchor, other):
        dot = (anchor * other).sum(-1, keepdim=True)
        if self.unoriented:
            return torch.where(dot < 0, -torch.ones_like(dot), torch.ones_like(dot))
        return torch.ones_like(dot)

    def align(self, anchor, other):
        return other * self.sign(anchor, other)

    def reference_signs(self, axes):
        if not self.unoriented:
            return torch.ones_like(axes[:, :1])
        first = axes[0].gather(0, axes[0].abs().argmax().reshape(1))
        first_sign = torch.where(first < 0, -torch.ones_like(first), torch.ones_like(first))
        adjacent = (axes[1:] * axes[:-1]).sum(-1)
        changes = torch.where(adjacent < 0, -torch.ones_like(adjacent), torch.ones_like(adjacent))
        return (first_sign * torch.cat((torch.ones_like(first_sign), changes.cumprod(0))))[:, None]

    def angle_degrees(self, rotation, reference_rotation):
        if self.spherical:
            return torch.zeros_like(rotation[..., 0, 0])
        if self.discrete_only:
            aligned = self.align_rotation(rotation, reference_rotation)
            cosine = ((rotation * aligned).sum((-1, -2)) - 1) / 2
            return torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
        a, b = self.world_axis(rotation), self.world_axis(reference_rotation)
        cosine = (a * b).sum(-1)
        if self.unoriented:
            cosine = cosine.abs()
        return torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
