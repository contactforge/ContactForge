import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def point_position(model, data, point):
    kind, name = point["kind"], point["name"]
    if kind == "site":
        return data.site_xpos[model.site(name).id].copy()
    if kind == "body":
        return data.xpos[model.body(name).id].copy()
    raise ValueError(f"Unknown point kind: {kind}")


def map_local_chain(human_chain, robot_chain, mode="bone_lengths"):
    human_bones = np.diff(human_chain, axis=-2)
    lengths = np.linalg.norm(human_bones, axis=-1)
    robot_lengths = np.linalg.norm(np.diff(robot_chain, axis=0), axis=-1)
    if np.any(lengths < 1e-8) or np.any(robot_lengths < 1e-8):
        raise ValueError("Skeleton has a zero-length bone")
    if mode == "bone_lengths":
        bones = human_bones / lengths[..., None] * robot_lengths[:, None]
        return np.concatenate(
            [
                np.broadcast_to(robot_chain[:1], human_chain[..., :1, :].shape),
                robot_chain[:1] + np.cumsum(bones, axis=-2),
            ],
            axis=-2,
        )
    raise ValueError(f"Unknown retargeting mode: {mode}")


def map_pen_relative(
    human_local, palm_pose, object_pose, robot_chain_local, human_from_robot
):
    human_lengths = np.median(
        np.linalg.norm(np.diff(human_local, axis=2), axis=-1), axis=0
    )
    robot_lengths = np.linalg.norm(np.diff(robot_chain_local, axis=1), axis=-1)
    ratios = robot_lengths.sum(-1) / human_lengths.sum(-1)
    scale = float(np.median(ratios))
    rotation = palm_pose[:, :3, :3]
    origin = palm_pose[:, :3, 3]
    human_world = (
        np.einsum("tij,tfkj->tfki", rotation, human_local) + origin[:, None, None]
    )
    pen_rotation = Rotation.from_quat(object_pose[:, [4, 5, 6, 3]]).as_matrix()
    pen_origin = object_pose[:, :3]
    in_pen = np.einsum(
        "tji,tfkj->tfki", pen_rotation, human_world - pen_origin[:, None, None]
    )
    anchor = in_pen[:, :, -1:]
    mapped_pen = anchor + scale * (in_pen - anchor)
    mapped_world = (
        np.einsum("tij,tfkj->tfki", pen_rotation, mapped_pen)
        + pen_origin[:, None, None]
    )

    root_rotation = rotation @ human_from_robot[:3, :3]
    calibrated_origin = origin + np.einsum(
        "tij,j->ti", rotation, human_from_robot[:3, 3]
    )
    desired_roots = mapped_world[:, :, 0]
    root_offsets = np.einsum("tij,fj->tfi", root_rotation, robot_chain_local[:, 0])
    root_origin = (desired_roots - root_offsets).mean(axis=1)
    root_pose = palm_pose.copy()
    root_pose[:, :3, :3] = root_rotation
    root_pose[:, :3, 3] = root_origin
    local_targets = np.einsum(
        "tji,tfkj->tfki", root_rotation, mapped_world - root_origin[:, None, None]
    )
    root_error = desired_roots - (root_origin[:, None] + root_offsets)
    return dict(
        scale=scale,
        per_finger_length_ratio=ratios,
        human_world=human_world,
        target_world=mapped_world,
        target_local=local_targets,
        root_pose=root_pose,
        root_translation=root_origin - calibrated_origin,
        root_fit_error=root_error,
        pen_relative_targets=mapped_pen,
        original_pen_relative=in_pen,
        robot_chain_local=robot_chain_local,
        mode="fixed_tip",
    )


def robot_targets(motion, model, adapter):
    validate_mapping(motion, model, adapter)
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    palm_id = model.site(adapter["palm_site"]).id
    rotation = data.site_xmat[palm_id].reshape(3, 3)
    origin = data.site_xpos[palm_id]
    names = motion["keypoint_names"].tolist()
    calibration = np.asarray(adapter["human_palm_from_robot_palm"])
    human_local = (motion["keypoints_local"] - calibration[:3, 3]) @ calibration[:3, :3]
    mapped, source, geometry = [], [], {}
    for finger, chain in adapter["fingers"].items():
        robot = np.array([point_position(model, data, p) for p in chain["points"]])
        robot = (robot - origin) @ rotation
        human = human_local[:, [names.index(n) for n in chain["human_points"]]]
        target = map_local_chain(human, robot, adapter.get("retargeting", {}).get("scale_mode", "bone_lengths"))
        mapped.append(target)
        source.append(human)
        human_lengths = np.median(
            np.linalg.norm(np.diff(human, axis=1), axis=-1), axis=0
        )
        robot_lengths = np.linalg.norm(np.diff(robot, axis=0), axis=-1)
        geometry[finger] = dict(
            root_local=robot[0].tolist(),
            robot_bone_lengths_m=robot_lengths.tolist(),
            human_bone_lengths_m=human_lengths.tolist(),
            length_ratios=(robot_lengths / human_lengths).tolist(),
        )

    wrist = motion["palm_pose"] @ calibration
    return wrist, np.stack(mapped, axis=1), np.stack(source, axis=1), geometry


def prescribed_wrist(model, adapter, poses):
    joints = [model.joint(n).id for n in adapter["wrist_joints"]]
    qadr = model.jnt_qposadr[joints]
    if adapter["wrist_chain"] != "xyz_xyz":
        raise ValueError("Provide a wrist inverse for this adapter's root chain")
    np.testing.assert_allclose(model.jnt_axis[joints], np.tile(np.eye(3), (2, 1)))
    np.testing.assert_array_equal(model.jnt_type[joints], [2, 2, 2, 3, 3, 3])
    data = mujoco.MjData(model)
    data.qpos[qadr] = 0
    mujoco.mj_kinematics(model, data)
    site = model.site(adapter["palm_site"]).id
    offset = data.site_xpos[site].copy()
    fixed_rotation = data.site_xmat[site].reshape(3, 3).copy()
    rotations = poses[:, :3, :3] @ fixed_rotation.T
    angles = np.unwrap(Rotation.from_matrix(rotations).as_euler("XYZ"), axis=0)
    translations = poses[:, :3, 3] - np.einsum("tij,j->ti", rotations, offset)
    values = np.c_[translations, angles]
    for q, pose in zip(values, poses):
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(data.site_xpos[site], pose[:3, 3], atol=1e-7)
        np.testing.assert_allclose(
            data.site_xmat[site].reshape(3, 3), pose[:3, :3], atol=1e-7
        )
    if np.any(values < model.jnt_range[joints, 0]) or np.any(
        values > model.jnt_range[joints, 1]
    ):
        raise ValueError("Prescribed wrist lies outside the model's coordinate range")
    return qadr, values


def validate_mapping(motion, model, adapter):
    policy = adapter.get("retargeting", {})
    for key, required in (("scale_mode", "bone_lengths"), ("palm_constraint", "prescribed"),
                          ("optimization_frame", "palm_local")):
        if policy.get(key, required) != required:
            raise ValueError(f"Unsupported {key}: this pipeline requires {required}")
    calibration = np.asarray(adapter["human_palm_from_robot_palm"], dtype=float)
    if calibration.shape != (4, 4) or not np.isfinite(calibration).all():
        raise ValueError("Palm calibration must be one finite, fixed 4x4 transform")
    np.testing.assert_allclose(calibration[3], [0, 0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(calibration[:3, :3].T @ calibration[:3, :3], np.eye(3), atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(calibration[:3, :3]), 1, atol=1e-7)
    palms = np.asarray(motion["palm_pose"])
    points = np.asarray(motion["keypoints_local"])
    names = list(motion["keypoint_names"])
    if palms.ndim != 3 or palms.shape[1:] != (4, 4) or not len(palms):
        raise ValueError("Human palm poses must have shape [frames,4,4]")
    if points.shape != (len(palms), len(names), 3) or len(set(names)) != len(names):
        raise ValueError("Human keypoint names and local coordinate shape disagree")
    if not np.isfinite(palms).all() or not np.isfinite(points).all():
        raise ValueError("Human motion contains non-finite poses or keypoints")
    np.testing.assert_allclose(palms[:, 3], np.tile([0, 0, 0, 1], (len(palms), 1)), atol=1e-8)
    np.testing.assert_allclose(np.swapaxes(palms[:, :3, :3], 1, 2) @ palms[:, :3, :3],
                               np.tile(np.eye(3), (len(palms), 1, 1)), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(palms[:, :3, :3]), 1, atol=1e-6)

    wrist = {model.joint(n).id for n in adapter["wrist_joints"]}
    if len(wrist) != 6:
        raise ValueError("Palm must have six distinct prescribed root joints")
    ancestors = set()
    body = int(model.site_bodyid[model.site(adapter["palm_site"]).id])
    while body:
        ancestors.add(body)
        body = int(model.body_parentid[body])
    finger_joints = []
    for finger in adapter["fingers"].values():
        if len(finger["human_points"]) != 4 or len(finger["points"]) != 4:
            raise ValueError("Each digit requires root, two intermediate points, and fingertip")
        if not set(finger["human_points"]).issubset(names):
            raise ValueError("Human configuration is missing required digit points")
        for name in finger.get("joints", []):
            joint = model.joint(name).id
            if joint in wrist or int(model.jnt_bodyid[joint]) in ancestors:
                raise ValueError("Finger optimization must not move the prescribed palm")
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("Finger variables must be scalar hinge joints")
            finger_joints.append(joint)
    if len(set(finger_joints)) != len(finger_joints):
        raise ValueError("A finger joint is configured more than once")
