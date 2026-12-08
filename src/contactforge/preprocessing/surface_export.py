"""Export calibrated contact patches using anatomy declared in the hand config.

Clipping and hull construction adapted from SPIDER (see LICENSES/SPIDER).
"""

import json
from pathlib import Path
import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from contactforge.tasks.contact.state import NAMES


def collision_mesh(model, geom):
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[32, 64])
        mesh.vertices[:, 2] -= (mesh.vertices[:, 2].min() + mesh.vertices[:, 2].max()) / 2
        return mesh
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=4, radius=size[0])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[geom]
        start = model.mesh_vertadr[mid]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mid]].copy()
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        normal = np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        )
        reverse = (normal * hull.equations[:, :3]).sum(1) < 0
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
        return trimesh.Trimesh(vertices, faces, process=False)
    raise ValueError(f"Unsupported finger collision geometry: {model.geom(geom).name}")


def clip_patch(mesh, axis, offset, low, high):
    values = mesh.vertices @ axis + offset
    face_values = values[mesh.faces]
    included = (face_values.min(1) >= low) & (face_values.max(1) <= high)
    triangles = list(mesh.triangles[included])
    crossing = (~included) & (face_values.max(1) >= low) & (face_values.min(1) <= high)
    for face in mesh.faces[crossing]:
        polygon = [v.copy() for v in mesh.vertices[face]]
        for threshold, sign in ((low, 1), (high, -1)):
            if not np.isfinite(threshold):
                continue
            output = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                da, db = (
                    sign * (a @ axis + offset - threshold),
                    sign * (b @ axis + offset - threshold),
                )
                if da >= 0:
                    output.append(a)
                if (da >= 0) != (db >= 0):
                    output.append(a + da / (da - db) * (b - a))
            polygon = output
            if not polygon:
                break
        for k in range(1, len(polygon) - 1):
            triangle = np.array([polygon[0], polygon[k], polygon[k + 1]])
            if (
                np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
                > 1e-14
            ):
                triangles.append(triangle)
    if not triangles:
        return None
    vertices = np.asarray(triangles).reshape(-1, 3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)


class SemanticSurface:
    def __init__(self, model, calibration_path, hand):
        self.model = model
        self.calibration = (
            calibration_path
            if isinstance(calibration_path, dict)
            else json.loads(Path(calibration_path).read_text())
        )
        self.bounds = np.array(self.calibration["boundaries"], dtype=float)
        assert self.bounds.shape == (5, 3) and (np.diff(self.bounds, axis=1) > 0).all()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.geom_finger = np.full(model.ngeom, -1, dtype=np.int32)
        self.axis = np.zeros((model.ngeom, 3))
        self.offset = np.zeros(model.ngeom)
        self.meshes = {}
        self.patches = []
        self.groups = [[] for _ in NAMES]
        for f, (finger, anatomy) in enumerate(hand.values["fingers"].items()):
            bodies = [model.body(name).id for name in anatomy["surface_bones"]]
            body_parts = {
                model.body(name).id: part for name, part in anatomy["surface_bodies"].items()
            }
            nodes = np.array([data.xpos[b] for b in bodies] + [data.site(anatomy["tip_site"]).xpos])
            for g in range(model.ngeom):
                if not (model.geom(g).name or "").startswith(hand.values["hand_collision_prefix"]):
                    continue
                if model.geom_bodyid[g] not in body_parts:
                    continue
                part = body_parts[model.geom_bodyid[g]]
                bone = nodes[part + 1] - nodes[part]
                axis_world = bone / np.dot(bone, bone)
                self.axis[g] = data.geom_xmat[g].reshape(3, 3).T @ axis_world
                self.offset[g] = part + (data.geom_xpos[g] - nodes[part]) @ axis_world
                self.geom_finger[g] = f
                mesh = collision_mesh(model, g)
                self.meshes[g] = mesh
                edges = np.r_[-np.inf, self.bounds[f], np.inf]
                for region in range(4):
                    patch = clip_patch(
                        mesh,
                        self.axis[g],
                        self.offset[g],
                        edges[region],
                        edges[region + 1],
                    )
                    if patch is not None:
                        self.groups[4 * f + region].append(len(self.patches))
                        self.patches.append((g, patch))
        assert all(self.groups)
