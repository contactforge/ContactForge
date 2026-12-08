import mujoco
import numpy as np
import torch


def rotation(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quaternion)
    return result.reshape(3, 3)


def object_condition(model, device):
    joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(joints) != 1:
        raise ValueError('Object-conditioned WM currently supports exactly one rigid object')
    body = model.jnt_bodyid[joints[0]]
    paired = np.zeros(model.ngeom, dtype=bool)
    paired[model.pair_geom1] = True
    paired[model.pair_geom2] = True
    geoms = np.flatnonzero(
        (model.geom_bodyid == body)
        & (paired | (model.geom_contype != 0) | (model.geom_conaffinity != 0))
    )
    points = []
    for geom in geoms:
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start : start + count]
        else:
            directions = np.array(
                [
                    (x, y, z)
                    for x in (-1.0, 0.0, 1.0)
                    for y in (-1.0, 0.0, 1.0)
                    for z in (-1.0, 0.0, 1.0)
                    if x or y or z
                ]
            )
            size = model.geom_size[geom]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                vertices = directions / np.linalg.norm(directions, axis=1, keepdims=True) * size[0]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = directions * size
            elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                angle = np.arange(16) * (2 * np.pi / 16)
                vertices = np.array(
                    [
                        (size[0] * np.cos(a), size[0] * np.sin(a), z)
                        for z in (-size[1], size[1])
                        for a in angle
                    ]
                )
                if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    vertices = np.concatenate(
                        (vertices, [[0, 0, -size[1] - size[0]], [0, 0, size[1] + size[0]]])
                    )
            else:
                raise ValueError(f'Unsupported object collision geom type: {kind}')
        points.append(vertices @ rotation(model.geom_quat[geom]).T + model.geom_pos[geom])
    cloud = np.unique(np.concatenate(points), axis=0)

    selected, distances = [], np.full(len(cloud), np.inf)
    index = 0
    for _ in range(32):
        selected.append(cloud[index])
        distances = np.minimum(distances, ((cloud - cloud[index]) ** 2).sum(1))
        index = int(distances.argmax())
    inertial_rotation = rotation(model.body_iquat[body])
    inertia = inertial_rotation @ np.diag(model.body_inertia[body]) @ inertial_rotation.T
    pairs = np.isin(model.pair_geom1, geoms) | np.isin(model.pair_geom2, geoms)
    pair_condition = (
        np.concatenate(
            (
                model.pair_friction[pairs].mean(0),
                model.pair_solref[pairs].mean(0),
                model.pair_solimp[pairs].mean(0),
            )
        )
        if pairs.any()
        else np.zeros(12)
    )
    dof = model.jnt_dofadr[joints[0]]
    values = np.concatenate(
        (
            [model.body_mass[body]],
            inertia.ravel(),
            model.body_ipos[body],
            model.geom_friction[geoms].mean(0),
            model.geom_solref[geoms].mean(0),
            model.geom_solimp[geoms].mean(0),
            pair_condition,
            model.dof_armature[dof : dof + 6],
            model.dof_frictionloss[dof : dof + 6],
            np.asarray(selected).ravel(),
        )
    )
    return torch.tensor(values, dtype=torch.float32, device=device)


def friction_condition(model, device):
    friction = np.unique(model.pair_friction, axis=0)
    if len(friction) != 1:
        raise ValueError('This experiment requires one shared friction vector across contact pairs')
    return torch.tensor(friction[0], dtype=torch.float32, device=device)
