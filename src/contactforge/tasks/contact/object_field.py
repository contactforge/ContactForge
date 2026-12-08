import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from contactforge.tasks.contact.signed import sample_fields, patch_distance, solid_points
from contactforge.tasks.contact.state import NAMES
from contactforge.tasks.object_condition import rotation
from contactforge.utils.torch_ops import geometry_matmul
from contactforge.utils.geometry import quat_to_mat


_FIELDS = {}


def primitive_distance(points, kind, size):
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return torch.linalg.vector_norm(points, dim=-1) - size[0]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        q = points.abs() - size
        return torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        delta = torch.cat(
            (points[:, :2], (points[:, 2] - points[:, 2].clamp(-size[1], size[1]))[:, None]), -1
        )
        return torch.linalg.vector_norm(delta, dim=-1) - size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        q = torch.stack(
            (
                torch.linalg.vector_norm(points[:, :2], dim=-1) - size[0],
                points[:, 2].abs() - size[1],
            ),
            -1,
        )
        return torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)
    raise ValueError(f'Unsupported object geom type: {kind}')


class ObjectContact:
    names = NAMES

    def __init__(self, model, data_dir, device, resolution=64, samples=8):
        self.device = torch.device(device)
        joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(joints) != 1:
            raise ValueError('All-region contact requires one rigid object')
        body = model.jnt_bodyid[joints[0]]
        paired = np.zeros(model.ngeom, bool)
        paired[model.pair_geom1] = paired[model.pair_geom2] = True
        self.object_geoms = np.flatnonzero(
            (model.geom_bodyid == body)
            & (paired | (model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        digest = hashlib.sha256()
        for geom in self.object_geoms:
            for array in (
                np.asarray(model.geom_type[geom]),
                model.geom_size[geom],
                model.geom_pos[geom],
                model.geom_quat[geom],
                solid_points(model, geom),
            ):
                digest.update(np.asarray(array).tobytes())
        key = (digest.hexdigest(), str(device), resolution)
        if key not in _FIELDS:
            _FIELDS[key] = self.build_field(model, resolution)
        self.fields, self.lo, self.hi = _FIELDS[key]

        if samples is None:
            return

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        points, geoms, valid = [], [], []
        with np.load(Path(data_dir) / 'semantic_surfaces20.npz') as archive:
            geom_ids = [model.geom(name).id for name in archive['geom_names'].tolist()]
            for group in archive['groups']:
                local, ids, world = [], [], []
                for slot in group[group >= 0]:
                    geom = geom_ids[slot]
                    vertices = archive[f'vertices_{slot}'].astype(np.float32)
                    cloud = np.concatenate((vertices, vertices[archive[f'faces_{slot}']].mean(1)))
                    local.append(cloud)
                    ids.append(np.full(len(cloud), geom, np.int64))
                    world.append(
                        cloud @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                    )
                if not local:
                    points.append(np.zeros((samples, 3)))
                    geoms.append(np.zeros(samples, np.int64))
                    valid.append(False)
                    continue
                local, ids, world = (
                    np.concatenate(local),
                    np.concatenate(ids),
                    np.concatenate(world),
                )
                selected, distances = [], np.full(len(world), np.inf)
                index = int(((world - world.mean(0)) ** 2).sum(1).argmin())
                for _ in range(samples):
                    selected.append(index)
                    distances = np.minimum(distances, ((world - world[index]) ** 2).sum(1))
                    index = int(distances.argmax())
                points.append(local[selected])
                geoms.append(ids[selected])
                valid.append(True)

        def tensor(value, dtype=torch.float32):
            return torch.tensor(np.asarray(value), device=device, dtype=dtype)

        self.points = tensor(points)
        self.geoms = tensor(geoms, torch.long)
        self.valid = tensor(valid, torch.bool)
        self.body_ids = tensor(model.geom_bodyid, torch.long)
        self.geom_p = tensor(model.geom_pos)
        self.geom_r = quat_to_mat(tensor(model.geom_quat))

    def build_field(self, model, resolution):
        clouds = [
            solid_points(model, g) @ rotation(model.geom_quat[g]).T + model.geom_pos[g]
            for g in self.object_geoms
        ]
        cloud = np.concatenate(clouds)
        lo, hi = cloud.min(0) - 0.01, cloud.max(0) + 0.01
        x, y, z = [np.linspace(a, b, resolution, dtype=np.float32) for a, b in zip(lo, hi)]
        zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
        points = np.stack((xx, yy, zz), -1).reshape(-1, 3)
        distances = []
        for geom in self.object_geoms:
            local = ((points - model.geom_pos[geom]) @ rotation(model.geom_quat[geom])).astype(
                np.float32
            )
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                from scipy.spatial import ConvexHull

                vertices = solid_points(model, geom).astype(np.float32)
                hull = ConvexHull(vertices)
                wp.init()
                mesh = wp.Mesh(
                    points=wp.array(vertices, dtype=wp.vec3, device=str(self.device)),
                    indices=wp.array(
                        hull.simplices.astype(np.int32).ravel(), dtype=int, device=str(self.device)
                    ),
                )
                values = wp.empty(len(local), dtype=wp.float32, device=str(self.device))
                wp.launch(
                    patch_distance,
                    dim=len(local),
                    inputs=[mesh.id, wp.array(local, dtype=wp.vec3, device=str(self.device))],
                    outputs=[values],
                    device=str(self.device),
                )
                distance = values.numpy()
                planes = torch.tensor(hull.equations, dtype=torch.float32)
                inside = torch.cat(
                    [
                        ((p @ planes[:, :3].T + planes[:, 3]).amax(-1) < 0)
                        for p in torch.from_numpy(local).split(2048)
                    ]
                ).numpy()
                distance[inside] *= -1
            else:
                distance = primitive_distance(
                    torch.from_numpy(local),
                    model.geom_type[geom],
                    torch.tensor(model.geom_size[geom], dtype=torch.float32),
                ).numpy()
            distances.append(distance)
        field = np.minimum.reduce(distances).reshape(1, 1, resolution, resolution, resolution)
        return tuple(
            torch.tensor(v, device=self.device, dtype=torch.float32) for v in (field, lo, hi)
        )

    def distances(self, state, kin, poses=None):
        shape = state[4].shape[:-1]
        positions, rotations = kin(state[4]) if poses is None else poses
        positions = positions.reshape(-1, positions.shape[-2], 3)
        rotations = rotations.reshape(-1, rotations.shape[-3], 3, 3)
        bodies = self.body_ids[self.geoms]
        rotation = geometry_matmul(rotations[:, bodies], self.geom_r[self.geoms])
        origin = positions[:, bodies] + geometry_matmul(
            rotations[:, bodies], self.geom_p[self.geoms, :, None]
        ).squeeze(-1)
        world = origin + geometry_matmul(rotation, self.points[..., None]).squeeze(-1)
        inverse = state[1].reshape(-1, 3, 3).transpose(-1, -2)[:, None, None]
        local = geometry_matmul(
            inverse, (world - state[0].reshape(-1, 1, 1, 3))[..., None]
        ).squeeze(-1)
        clipped = torch.maximum(self.lo, torch.minimum(self.hi, local))
        grid = (2 * (clipped - self.lo) / (self.hi - self.lo) - 1).reshape(1, 1, 1, -1, 3)
        distance = sample_fields(self.fields, grid).reshape(local.shape[:-1])
        outside = torch.linalg.vector_norm(local - clipped, dim=-1)
        distance = torch.where(outside > 0, distance.abs() + outside, distance).amin(-1)

        return torch.where(self.valid, distance, 1.0).reshape(*shape, 20)


def region_scores(distance, labels, valid, *, threshold=0.003, tolerance=0.0005, scale=0.001):
    excess = torch.relu(-distance - tolerance) / scale
    gate = (1 - excess).clamp(0, 1)
    unexpected = (torch.relu((threshold - distance) / threshold).square() * (~labels & valid)).sum(
        -1
    )
    penetration = (excess.square() * valid).sum(-1)
    return gate, unexpected, penetration
