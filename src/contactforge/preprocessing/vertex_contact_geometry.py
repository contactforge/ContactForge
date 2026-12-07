from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp


@wp.func
def _triangle_distance_squared(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= wp.float64(0.0) and d2 <= wp.float64(0.0):
        return wp.dot(ap, ap)
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= wp.float64(0.0) and d4 <= d3:
        return wp.dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= wp.float64(0.0) and d1 >= wp.float64(0.0) and d3 <= wp.float64(0.0):
        delta = p - (a + ab * (d1 / (d1 - d3)))
        return wp.dot(delta, delta)
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= wp.float64(0.0) and d5 <= d6:
        return wp.dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= wp.float64(0.0) and d2 >= wp.float64(0.0) and d6 <= wp.float64(0.0):
        delta = p - (a + ac * (d2 / (d2 - d6)))
        return wp.dot(delta, delta)
    va = d3 * d6 - d5 * d4
    if va <= wp.float64(0.0) and d4 - d3 >= wp.float64(0.0) and d5 - d6 >= wp.float64(0.0):
        delta = p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))))
        return wp.dot(delta, delta)
    inverse = wp.float64(1.0) / (va + vb + vc)
    delta = p - (a + ab * (vb * inverse) + ac * (vc * inverse))
    return wp.dot(delta, delta)


@wp.kernel
def _vertex_distances(mesh: wp.uint64, points: wp.array(dtype=wp.vec3),
                      max_distance: float, distances: wp.array(dtype=float)):
    index = wp.tid()
    point = points[index]
    distances[index] = -1.0
    if wp.isfinite(point[0]) and wp.isfinite(point[1]) and wp.isfinite(point[2]):
        query = wp.mesh_query_point_no_sign(mesh, point, max_distance)
        if query.result:
            p = wp.vec3d(point)
            a = wp.vec3d(wp.mesh_get_point(mesh, query.face * 3))
            b = wp.vec3d(wp.mesh_get_point(mesh, query.face * 3 + 1))
            c = wp.vec3d(wp.mesh_get_point(mesh, query.face * 3 + 2))
            best = _triangle_distance_squared(p, a, b, c)

            radius = wp.float32(wp.sqrt(best)) + 1.0e-6
            bounds = wp.vec3(radius, radius, radius)
            candidates = wp.mesh_query_aabb(mesh, point - bounds, point + bounds)
            face = int(0)
            while wp.mesh_query_aabb_next(candidates, face):
                a = wp.vec3d(wp.mesh_get_point(mesh, face * 3))
                b = wp.vec3d(wp.mesh_get_point(mesh, face * 3 + 1))
                c = wp.vec3d(wp.mesh_get_point(mesh, face * 3 + 2))
                best = wp.min(best, _triangle_distance_squared(p, a, b, c))
            distances[index] = wp.float32(wp.sqrt(best))


def load_object_mesh(path):
    scene = trimesh.load(Path(path), force='scene')
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        part = scene.geometry[name].copy()
        part.apply_transform(transform)
        part.apply_scale(.001)
        parts.append(part)
    if not parts:
        raise ValueError(f'Object scene has no triangle geometry: {path}')
    mesh = trimesh.util.concatenate(parts)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'Object mesh is empty or non-finite: {path}')
    triangles = mesh.triangles
    e0, e1 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    e2 = triangles[:, 2] - triangles[:, 1]
    denominator = (e0 * e0 + e1 * e1 + e2 * e2).sum(axis=1)
    area = np.linalg.norm(np.cross(e0, e1), axis=1)

    keep = (denominator > 0) & (area >= 1e-6 * denominator)
    removed = int((~keep).sum())
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces):
        raise ValueError(f'Object mesh has no nondegenerate triangles: {path}')
    mesh.metadata.update(source=str(Path(path)), unit_scale=.001,
                         removed_degenerate_faces=removed)
    return mesh


class VertexDistances:
    def __init__(self, mesh, device='cuda:0', max_distance=1000.):
        wp.init()
        self.device = torch.device(device)
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.max_distance = float(max_distance)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32).reshape(-1)
        if not len(faces):
            raise ValueError('Cannot query an empty triangle mesh')
        self._vertices = torch.as_tensor(vertices, device=self.device).contiguous()
        self._indices = torch.as_tensor(faces, device=self.device).contiguous()
        self._ready = None
        if self.device.type == 'cuda':
            stream = torch.cuda.current_stream(self.device)
            with wp.ScopedStream(wp.stream_from_torch(stream)):
                self.mesh = wp.Mesh(points=wp.from_torch(self._vertices, dtype=wp.vec3),
                                    indices=wp.from_torch(self._indices, dtype=wp.int32))
            self._ready = torch.cuda.Event()
            self._ready.record(stream)
        else:
            self.mesh = wp.Mesh(points=wp.from_torch(self._vertices, dtype=wp.vec3),
                                indices=wp.from_torch(self._indices, dtype=wp.int32))

    @torch.no_grad()
    def query(self, points):
        if points.ndim not in (2, 3) or points.shape[-1] != 3:
            raise ValueError('Expected points with shape [N,3] or [frames,vertices,3]')
        shape = points.shape[:-1]
        points = points.to(device=self.device, dtype=torch.float32).contiguous().reshape(-1, 3)
        distances = torch.empty(len(points), dtype=torch.float32, device=self.device)
        if not len(points):
            return distances.reshape(shape)
        stream = None
        if self.device.type == 'cuda':
            torch_stream = torch.cuda.current_stream(self.device)
            torch_stream.wait_event(self._ready)
            points.record_stream(torch_stream)
            distances.record_stream(torch_stream)
            stream = wp.stream_from_torch(torch_stream)
        wp.launch(_vertex_distances, dim=len(points),
                  inputs=[self.mesh.id, wp.from_torch(points, dtype=wp.vec3), self.max_distance],
                  outputs=[wp.from_torch(distances, dtype=wp.float32)],
                  device=str(self.device), stream=stream)
        return distances.reshape(shape)


def cpu_reference(mesh, points):
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()

    mesh = mesh.copy()
    mesh.apply_scale(1000.)
    points = np.asarray(points, dtype=np.float64) * 1000.
    shape = points.shape[:-1]
    flat = points.reshape(-1, 3)
    distances = np.empty(len(flat), dtype=np.float64)
    try:
        import rtree
    except ImportError:
        from scipy.spatial import cKDTree
        triangles = mesh.triangles
        centres = triangles.mean(axis=1)
        radius = np.linalg.norm(triangles - centres[:, None], axis=2).max()
        tree = cKDTree(centres)
        upper, _ = cKDTree(mesh.vertices).query(flat)
        for index, point in enumerate(flat):
            ids = tree.query_ball_point(point, upper[index] + radius + 1e-12)
            closest = trimesh.triangles.closest_point(
                triangles[ids], np.broadcast_to(point, (len(ids), 3)))
            distances[index] = np.linalg.norm(closest - point, axis=1).min()
        return distances.reshape(shape) / 1000.
    for start in range(0, len(flat), 4096):
        stop = min(start + 4096, len(flat))
        _, distances[start:stop], _ = trimesh.proximity.closest_point(mesh, flat[start:stop])
    return distances.reshape(shape) / 1000.


def hysteresis(distance_np, initial=None, enter=.003, exit=.005):
    distances = np.asarray(distance_np)
    if distances.ndim != 2 or not 0 < enter <= exit:
        raise ValueError('Expected [frame,vertex] distances and 0 < enter <= exit')
    if not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError('Contact distances contain failed or non-finite queries')
    state = (np.zeros(distances.shape[1], dtype=bool) if initial is None
             else np.asarray(initial, dtype=bool).copy())
    if state.shape != distances.shape[1:]:
        raise ValueError('Initial contact state does not match vertex count')
    labels = np.empty(distances.shape, dtype=bool)
    for frame, row in enumerate(distances):
        state = (row < enter) | (state & (row < exit))
        labels[frame] = state
    return labels, state
