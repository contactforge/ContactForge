import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch

from contactforge.utils.torch_ops import geometry_matmul
from torch.nn import functional as F
import warp as wp

from contactforge.tasks.contact.state import NAMES
from contactforge.utils.geometry import quat_to_mat


_CACHE = {}


@torch.compiler.disable
def sample_fields(fields, grid):
    return F.grid_sample(fields, grid, mode='bilinear', padding_mode='border', align_corners=True)


@wp.kernel
def patch_distance(mesh: wp.uint64, points: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point(mesh, points[i], 1000.0)
    closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    out[i] = wp.length(points[i] - closest)


def solid_points(model, geom):
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        from contactforge.tasks.robot.collision_hulls import hull_vertices

        return hull_vertices(model, model.geom_dataid[geom])
    extent = size.copy()
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        extent[:] = size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        extent = np.array([size[0], size[0], size[1] + size[0]])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        extent = np.array([size[0], size[0], size[1]])
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * extent


def inside_solid(points, model, geom):
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.linalg.norm(points, axis=-1) < size[0]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return (np.abs(points) < size).all(-1)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return ((points / size) ** 2).sum(-1) < 1
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        delta = points.copy()
        delta[:, 2] -= np.clip(points[:, 2], -size[1], size[1])
        return np.linalg.norm(delta, axis=-1) < size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return (np.linalg.norm(points[:, :2], axis=-1) < size[0]) & (np.abs(points[:, 2]) < size[1])
    if kind != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f'Unsupported contact solid: {kind}')
    from scipy.spatial import ConvexHull

    planes = ConvexHull(solid_points(model, geom)).equations.astype(np.float32)
    normal, offset = torch.from_numpy(planes[:, :3].copy()), torch.from_numpy(planes[:, 3].copy())
    return np.concatenate(
        [
            ((torch.from_numpy(p) @ normal.T + offset).amax(-1) < 0).numpy()
            for p in np.array_split(points, max(1, len(points) // 2048))
        ]
    )


class SignedContact:
    names = NAMES
    label_filename = 'contact_labels20'

    def __init__(self, model, data_dir, device, resolution=64):
        self.model = model
        self.device = torch.device(device)
        path = Path(data_dir) / 'semantic_surfaces20.npz'
        digest = hashlib.sha256()
        with np.load(path) as archive:
            for name in sorted(archive.files):
                digest.update(name.encode())
                digest.update(archive[name].tobytes())
            for name in archive['geom_names'].tolist():
                geom = model.geom(name).id
                digest.update(np.asarray([geom, model.geom_type[geom]]).tobytes())
                digest.update(model.geom_size[geom].tobytes())
                digest.update(solid_points(model, geom).tobytes())
        signature = digest.hexdigest()
        key = (signature, str(self.device), resolution)
        if key not in _CACHE:
            _CACHE[key] = self.build(model, path, resolution)
        self.fields, self.lo, self.hi, self.patch_geoms, self.region_slots, self.valid = _CACHE[key]
        self.groups = [
            sorted(set(self.patch_geoms[slots[valid]].tolist()))
            for slots, valid in zip(self.region_slots, self.valid)
        ]
        self.slot_fields = self.fields[self.region_slots.flatten()].contiguous()
        self.body_ids = torch.tensor(model.geom_bodyid.copy(), device=device, dtype=torch.long)
        self.geom_p = torch.tensor(model.geom_pos.copy(), device=device, dtype=torch.float32)
        self.geom_r = quat_to_mat(
            torch.tensor(model.geom_quat.copy(), device=device, dtype=torch.float32)
        )

    def build(self, model, path, resolution):
        wp.init()
        fields, lower, upper = [], [], []
        with np.load(path) as archive:
            geoms = [model.geom(name).id for name in archive['geom_names'].tolist()]
            groups = archive['groups'].copy()
            for i, geom in enumerate(geoms):
                vertices = archive[f'vertices_{i}'].astype(np.float32)
                solid = solid_points(model, geom)
                lo = np.minimum(vertices.min(0), solid.min(0)).astype(np.float32) - 0.02
                hi = np.maximum(vertices.max(0), solid.max(0)).astype(np.float32) + 0.02
                x, y, z = [np.linspace(a, b, resolution, dtype=np.float32) for a, b in zip(lo, hi)]
                zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
                points = np.stack((xx, yy, zz), -1).reshape(-1, 3)
                mesh = wp.Mesh(
                    points=wp.array(vertices, dtype=wp.vec3, device=str(self.device)),
                    indices=wp.array(
                        archive[f'faces_{i}'].ravel(), dtype=int, device=str(self.device)
                    ),
                )
                values = wp.empty(len(points), dtype=wp.float32, device=str(self.device))
                wp.launch(
                    patch_distance,
                    dim=len(points),
                    inputs=[mesh.id, wp.array(points, dtype=wp.vec3, device=str(self.device))],
                    outputs=[values],
                    device=str(self.device),
                )
                distance = values.numpy()
                distance[inside_solid(points, model, geom)] *= -1
                fields.append(distance.reshape(resolution, resolution, resolution))
                lower.append(lo)
                upper.append(hi)

        def tensor(value, dtype=torch.float32):
            return torch.tensor(np.asarray(value), device=self.device, dtype=dtype)

        return (
            tensor(fields)[:, None],
            tensor(lower),
            tensor(upper),
            tensor(geoms, torch.long),
            tensor(groups.clip(min=0), torch.long),
            tensor(groups >= 0, torch.bool),
        )

    def gaps(self, state, kin, active, targets, cutoff, poses=None):
        shape = state[4].shape[:-1]
        positions, rotations = kin(state[4]) if poses is None else poses
        positions = positions.reshape(-1, positions.shape[-2], 3)
        rotations = rotations.reshape(-1, rotations.shape[-3], 3, 3)

        slots = self.region_slots.flatten()
        geoms = self.patch_geoms[slots]
        bodies = self.body_ids[geoms]
        rotation = geometry_matmul(rotations[:, bodies], self.geom_r[geoms])
        origin = positions[:, bodies] + (
            geometry_matmul(rotations[:, bodies], self.geom_p[geoms, :, None])
        ).squeeze(-1)
        target = (
            targets.reshape(-1, 20, 3)[:, :, None]
            .expand(-1, -1, self.region_slots.shape[1], -1)
            .flatten(1, 2)
        )
        local = (geometry_matmul(rotation.transpose(-1, -2), (target - origin)[..., None])).squeeze(
            -1
        )
        lo, hi = self.lo[slots], self.hi[slots]
        clipped = torch.maximum(lo, torch.minimum(hi, local))
        grid = (2 * (clipped - lo) / (hi - lo) - 1).permute(1, 0, 2)[:, None, None]
        distance = sample_fields(self.slot_fields, grid)[:, 0, 0, 0].T

        outside = torch.linalg.vector_norm(local - clipped, dim=-1)
        distance = torch.where(outside > 0, distance.abs() + outside, distance)
        distance = distance.reshape(-1, 20, self.region_slots.shape[1])
        score = torch.where(self.valid, distance.abs(), float('inf'))
        chosen = score.argmin(-1, keepdim=True)
        distance = distance.gather(-1, chosen).squeeze(-1)
        distance = torch.where(self.valid.any(-1), distance.clamp(-cutoff, cutoff), cutoff)
        return torch.where(active.reshape(-1, 20), distance, 0.0).reshape(*shape, 20)


def contact_quality(distance, scale, tolerance, penetration_scale):
    quality = 1 / (1 + (distance / scale).square())
    excess = torch.relu(-distance - tolerance) / penetration_scale
    return quality - excess.square()
