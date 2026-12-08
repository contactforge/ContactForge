import mujoco
import numpy as np
import torch
import warp as wp

from contactforge.tasks.contact.object_field import primitive_distance
from contactforge.tasks.contact.signed import solid_points
from contactforge.tasks.object_condition import rotation


@wp.kernel
def signed_mesh_distance(mesh: wp.uint64, points: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point(mesh, points[i], 1.0e10)
    closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    out[i] = query.sign * wp.length(points[i] - closest)


@wp.kernel
def mapped_surface_distance(
    points: wp.array[wp.vec3],
    bodies: wp.array[wp.int32],
    positions: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.mat33],
    object_positions: wp.array[wp.vec3],
    object_rotations: wp.array[wp.mat33],
    kinds: wp.array[wp.int32],
    origins: wp.array[wp.vec3],
    geom_rotations: wp.array[wp.mat33],
    sizes: wp.array[wp.vec3],
    meshes: wp.array[wp.uint64],
    out: wp.array2d[float],
):
    env, point = wp.tid()
    body = bodies[point]
    world = positions[env, body] + rotations[env, body] * points[point]
    local = wp.transpose(object_rotations[env]) * (world - object_positions[env])
    best = float(1.0e10)
    for geom in range(kinds.shape[0]):
        p = wp.transpose(geom_rotations[geom]) * (local - origins[geom])
        size = sizes[geom]
        kind = kinds[geom]
        distance = float(1.0e10)
        if kind == 7:
            query = wp.mesh_query_point(meshes[geom], p, 1.0e10)
            closest = wp.mesh_eval_position(meshes[geom], query.face, query.u, query.v)
            distance = query.sign * wp.length(p - closest)
        elif kind == 2:
            distance = wp.length(p) - size[0]
        elif kind == 3:
            delta = wp.vec3(p[0], p[1], p[2] - wp.clamp(p[2], -size[1], size[1]))
            distance = wp.length(delta) - size[0]
        elif kind == 5:
            cylinder_q = wp.vec2(wp.length(wp.vec2(p[0], p[1])) - size[0], wp.abs(p[2]) - size[1])
            distance = wp.length(wp.vec2(wp.max(cylinder_q[0], 0.0), wp.max(cylinder_q[1], 0.0)))
            distance += wp.min(wp.max(cylinder_q[0], cylinder_q[1]), 0.0)
        elif kind == 6:
            box_q = wp.vec3(wp.abs(p[0]), wp.abs(p[1]), wp.abs(p[2])) - size
            distance = wp.length(
                wp.vec3(wp.max(box_q[0], 0.0), wp.max(box_q[1], 0.0), wp.max(box_q[2], 0.0))
            )
            distance += wp.min(wp.max(box_q[0], wp.max(box_q[1], box_q[2])), 0.0)
        best = wp.min(best, distance)
    out[env, point] = best


class PointObjectSurface:
    def __init__(self, model, device):
        self.device = torch.device(device)
        joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(joints) != 1:
            raise ValueError('Mapped point contact requires one rigid object')
        body = model.jnt_bodyid[joints[0]]
        paired = np.zeros(model.ngeom, bool)
        paired[model.pair_geom1] = paired[model.pair_geom2] = True
        self.object_geoms = np.flatnonzero(
            (model.geom_bodyid == body)
            & (paired | (model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        self.surfaces = []
        for geom in self.object_geoms:
            kind = int(model.geom_type[geom])
            mesh = None
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                from scipy.spatial import ConvexHull

                vertices = solid_points(model, geom).astype(np.float32)
                hull = ConvexHull(vertices)
                faces = hull.simplices.astype(np.int32)
                triangles = vertices[faces]
                normals = np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                )
                reverse = (normals * hull.equations[:, :3]).sum(-1) < 0
                faces[reverse] = faces[reverse][:, [0, 2, 1]]
                wp.init()
                mesh = wp.Mesh(
                    points=wp.array(vertices, dtype=wp.vec3, device=str(self.device)),
                    indices=wp.array(faces.ravel(), dtype=int, device=str(self.device)),
                )

            def tensor(value):
                return torch.tensor(
                    np.asarray(value).copy(), dtype=torch.float32, device=self.device
                )

            self.surfaces.append(
                (
                    kind,
                    tensor(model.geom_pos[geom]),
                    tensor(rotation(model.geom_quat[geom])),
                    tensor(model.geom_size[geom]),
                    mesh,
                )
            )
        kinds = model.geom_type[self.object_geoms].astype(np.int32)
        if not np.isin(kinds, [2, 3, 5, 6, 7]).all():
            raise ValueError(f'Unsupported object geom types: {kinds}')
        wp.init()
        self.mapped_surfaces = (
            wp.array(kinds, dtype=wp.int32, device=str(self.device)),
            wp.array(
                model.geom_pos[self.object_geoms].astype(np.float32),
                dtype=wp.vec3,
                device=str(self.device),
            ),
            wp.array(
                np.stack([rotation(model.geom_quat[g]) for g in self.object_geoms]).astype(
                    np.float32
                ),
                dtype=wp.mat33,
                device=str(self.device),
            ),
            wp.array(
                model.geom_size[self.object_geoms].astype(np.float32),
                dtype=wp.vec3,
                device=str(self.device),
            ),
            wp.array(
                np.array(
                    [s[-1].id if s[-1] is not None else 0 for s in self.surfaces], dtype=np.uint64
                ),
                dtype=wp.uint64,
                device=str(self.device),
            ),
        )

    @torch.compiler.disable
    @torch.no_grad()
    def mapped_distances(self, points, bodies, positions, rotations, origin, rotation_matrix):
        result = torch.empty((len(positions), len(points)), device=self.device)
        wp.launch(
            mapped_surface_distance,
            dim=result.shape,
            inputs=[
                wp.from_torch(points, dtype=wp.vec3),
                wp.from_torch(bodies, dtype=wp.int32),
                wp.from_torch(positions.contiguous(), dtype=wp.vec3),
                wp.from_torch(rotations.contiguous(), dtype=wp.mat33),
                wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                wp.from_torch(rotation_matrix.contiguous(), dtype=wp.mat33),
                *self.mapped_surfaces,
            ],
            outputs=[wp.from_torch(result)],
            device=str(self.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(self.device))
            if self.device.type == 'cuda'
            else None,
        )
        return result

    @torch.compiler.disable
    @torch.no_grad()
    def distances(self, points):
        shape = points.shape[:-1]
        points = points.reshape(-1, 3)
        distances = []
        for kind, origin, rotation_matrix, size, mesh in self.surfaces:
            local = ((points - origin) @ rotation_matrix).contiguous()
            if mesh is None:
                distance = primitive_distance(local, kind, size)
            else:
                distance = torch.empty(len(local), device=self.device, dtype=torch.float32)
                stream = (
                    wp.stream_from_torch(torch.cuda.current_stream(self.device))
                    if self.device.type == 'cuda'
                    else None
                )
                wp.launch(
                    signed_mesh_distance,
                    dim=len(local),
                    inputs=[mesh.id, wp.from_torch(local, dtype=wp.vec3)],
                    outputs=[wp.from_torch(distance)],
                    device=str(self.device),
                    stream=stream,
                )
            distances.append(distance)
        return torch.stack(distances).amin(0).reshape(shape)
