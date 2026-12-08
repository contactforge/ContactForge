from functools import lru_cache
import hashlib
import json

import mujoco

from contactforge.utils.paths import project_path


def collision_meshes(model):
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    active[model.pair_geom1] = active[model.pair_geom2] = True
    return sorted(
        set(
            int(i)
            for i in model.geom_dataid[active & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)]
        )
    )


def mesh_key(model, mesh):
    vertex, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    face, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    digest = hashlib.sha256()
    digest.update(model.mesh_vert[vertex : vertex + count].tobytes())
    digest.update(model.mesh_face[face : face + faces].tobytes())
    return digest.hexdigest()


@lru_cache(None)
def read_profile(path):
    return json.loads(project_path(path).read_text())


@lru_cache(None)
def profile_signature(path):
    return hashlib.sha256(project_path(path).read_bytes()).hexdigest()


def apply_profile(spec, original, profile):
    entries = read_profile(profile)['meshes']
    meshes = {mesh.name: mesh for mesh in spec.meshes}
    for mesh in collision_meshes(original):
        cap = entries.get(mesh_key(original, mesh), {}).get('maxhullvert', 0)
        if cap:
            meshes[original.mesh(mesh).name].maxhullvert = cap


def hull_vertices(model, mesh):
    address = model.mesh_graphadr[mesh]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    if address < 0:
        return model.mesh_vert[start : start + count].copy()
    count = int(model.mesh_graph[address])
    indices = model.mesh_graph[address + 2 + count : address + 2 + 2 * count]
    return model.mesh_vert[start + indices].copy()
