from pathlib import Path

import mujoco
import numpy as np


from contactforge.tasks.robot.hand import HandConfig
from contactforge.tasks.robot.joint_limits import apply_model_position_limits


def load_scene(
    path: str | Path,
    ignore_wrist_table_penetration: bool = False,
    hand=None,
    collision_mesh_profile=None,
):
    hand = hand or HandConfig.from_data(Path(path).parent)

    wrist_geoms = set(hand.values["wrist_collision_geoms"])
    if not ignore_wrist_table_penetration and not collision_mesh_profile:
        model = mujoco.MjModel.from_xml_path(str(path))
        return hand.apply_wrist_limits(apply_model_position_limits(model, hand.values['name']))
    original = mujoco.MjModel.from_xml_path(str(path))
    spec = mujoco.MjSpec.from_file(str(path))
    hand_geoms = wrist_geoms | {
        original.geom(g).name
        for g in range(original.ngeom)
        if original.geom(g).name.startswith(hand.values["hand_collision_prefix"])
    }
    tables = (
        np.flatnonzero(original.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        if ignore_wrist_table_penetration
        else []
    )
    table_names = {original.geom(int(g)).name for g in tables}

    for pair in list(spec.pairs):
        if (pair.geomname1 in hand_geoms and pair.geomname2 in table_names) or (
            pair.geomname2 in hand_geoms and pair.geomname1 in table_names
        ):
            spec.delete(pair)
    if collision_mesh_profile:
        from contactforge.tasks.robot.collision_hulls import apply_profile

        apply_profile(spec, original, collision_mesh_profile)
    model = spec.compile()
    if collision_mesh_profile:
        for name in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
            getattr(model, name)[:] = getattr(original, name)
        mujoco.mj_setConst(model, mujoco.MjData(model))
    hand_ids = [g for g in range(model.ngeom) if model.geom(g).name in hand_geoms]
    tables = [g for g in range(model.ngeom) if model.geom(g).name in table_names]

    used = int(np.bitwise_or.reduce(model.geom_contype | model.geom_conaffinity))
    bit = 1
    for table in tables:
        while used & bit:
            bit <<= 1
        allowed = (
            (model.geom_contype & model.geom_conaffinity[table])
            | (model.geom_conaffinity & model.geom_contype[table])
        ) != 0
        allowed[hand_ids] = False
        allowed[table] = False
        model.geom_contype[allowed] |= bit
        model.geom_contype[table] = 0
        model.geom_conaffinity[table] = bit
        used |= bit

    model.body_contype[:] = 0
    model.body_conaffinity[:] = 0
    np.bitwise_or.at(model.body_contype, model.geom_bodyid, model.geom_contype)
    np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, model.geom_conaffinity)
    return hand.apply_wrist_limits(apply_model_position_limits(model, hand.values['name']))
