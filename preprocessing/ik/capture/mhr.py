# Copyright (c) Meta Platforms, Inc. and affiliates.

# Licensed under the license in the repository root.


from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import loguru
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def continuous_quaternions(xyzw: np.ndarray) -> np.ndarray:
    quat = np.asarray(xyzw, dtype=np.float64)[..., [3, 0, 1, 2]].copy()
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    dots = np.sum(quat[1:] * quat[:-1], axis=-1)
    signs = np.concatenate(
        [np.ones_like(dots[:1]), np.cumprod(np.where(dots < 0, -1, 1), axis=0)],
        axis=0,
    )
    if len(quat) > 1:
        quat *= signs[..., None]
    return quat


def transform_to_qpos(transforms: np.ndarray) -> np.ndarray:
    quat = continuous_quaternions(Rotation.from_matrix(transforms[:, :3, :3]).as_quat())
    return np.concatenate([transforms[:, :3, 3], quat], axis=-1)


def world_alignment(z_offset: float) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    transform[2, 3] = z_offset
    return transform


def skeleton_to_keypoints(
    joints: np.ndarray,
    wrist_positions: np.ndarray,
    joint_names: list[str],
    palm_poses: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = [
        joint_names.index(f"r_{finger}{suffix}")
        for finger in FINGERS
        for suffix in ("1", "2", "3", "_null")
    ]
    keypoints = np.concatenate(
        [wrist_positions[:, None], joints[:, indices, :3]], axis=1
    )
    if palm_poses is None:
        z_axis = keypoints[:, 9] - keypoints[:, 0]
        z_axis /= np.linalg.norm(z_axis, axis=-1, keepdims=True)
        y_aux = keypoints[:, 5] - keypoints[:, 13]
        x_axis = np.cross(y_aux, z_axis)
        x_axis /= np.linalg.norm(x_axis, axis=-1, keepdims=True)
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.stack([x_axis, y_axis, z_axis], axis=-1)
        wrist = np.concatenate(
            [
                wrist_positions,
                continuous_quaternions(Rotation.from_matrix(rotation).as_quat()),
            ],
            axis=-1,
        )
    else:
        wrist = transform_to_qpos(palm_poses)
    tips = np.zeros((len(joints), 5, 7), dtype=np.float64)
    tips[:, :, :3] = keypoints[:, [4, 8, 12, 16, 20]]

    tips[:, :, 3] = 1.0
    return wrist, tips, keypoints


def load_object_parts(path: Path, mesh_scale: float) -> list[trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene")
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        part = scene.geometry[geometry_name].copy()
        if part.visual.kind == "texture":
            colors = np.asarray(part.visual.to_color().vertex_colors)

            if colors.shape in ((4,), (1, 4)):
                colors = np.broadcast_to(colors.reshape(1, 4), (len(part.vertices), 4)).copy()
            if colors.shape != (len(part.vertices), 4):
                raise ValueError(
                    f"Invalid vertex colors for {geometry_name}: "
                    f"{colors.shape}, expected {(len(part.vertices), 4)}"
                )
            part.visual = trimesh.visual.ColorVisuals(mesh=part, vertex_colors=colors)
        part.apply_transform(transform)
        part.apply_scale(mesh_scale)
        parts.append(part)
    return parts


def load_mhr_model(source_dir: Path, device: str):
    spec = importlib.util.spec_from_file_location(
        "spider_capture_mhr_hand", source_dir / "mhr_hand.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MHRHand.from_file(
        str(source_dir / "right_lod1.pth"), device=device
    ).eval()


def calibrate_mhr_root_to_palm(model, capture: dict, device: str = "cpu") -> np.ndarray:
    params = [
        torch.as_tensor(capture[key][:1], dtype=torch.float32, device=device)
        for key in ("pose_params", "scaling_params", "blend_params")
    ]
    params[0] = torch.zeros_like(params[0])
    identity_pose = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32, device=device
    )
    with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
        _, joints = model(*params, identity_pose)
    wrist, _, _ = skeleton_to_keypoints(
        joints.cpu().numpy(), np.zeros((1, 3)), model.joint_names
    )
    root_from_palm = np.eye(4)
    root_from_palm[:3, :3] = Rotation.from_quat(wrist[0, [4, 5, 6, 3]]).as_matrix()
    return root_from_palm


def decode(
    source_dir: Path,
    dataset_dir: Path,
    mesh_scale: float = 0.001,
    z_offset: float = 0.0,
    start_frame: int = 0,
    end_frame: int | None = None,
    batch_size: int = 256,
    device: str = "cpu",
):
    source_fps = 400.0
    if batch_size < 1 or mesh_scale <= 0:
        raise ValueError("Batch size and mesh scale must be positive")
    source_dir = source_dir.resolve()
    dataset_dir = dataset_dir.resolve()
    with np.load(source_dir / "right_hand_post_refined.npz") as archive:
        hand = {key: archive[key] for key in archive.files}
    with np.load(source_dir / "red_pen_refined.npz") as archive:
        objects = {key: archive[key] for key in archive.files}
    count = len(hand["pose_params"])
    if len(objects["Ts_obj_to_world"]) != count:
        raise ValueError("Hand and object captures must have aligned frame counts")
    frame_indices = np.arange(count)[start_frame:end_frame]
    if len(frame_indices) < 2:
        raise ValueError("Select at least two captured frames")
    selected = {
        key: hand[key][frame_indices]
        for key in ("pose_params", "scaling_params", "blend_params", "global_pose")
    }
    transform = world_alignment(z_offset)
    hand_poses = transform @ selected["global_pose"]
    object_poses = transform @ objects["Ts_obj_to_world"][frame_indices]
    model = load_mhr_model(source_dir, device)
    root_from_palm = calibrate_mhr_root_to_palm(
        model, hand, device
    )
    palm_poses = hand_poses @ root_from_palm
    if not np.array_equal(model.faces.cpu().numpy(), hand["faces"]):
        raise ValueError("Capture topology does not match the supplied MHR checkpoint")
    semantics = torch.load(
        source_dir / "right_lod1_joint_semantic_labels.pth",
        map_location="cpu",
        weights_only=True,
    )
    for name, index in zip(
        semantics["label_joint_names"], semantics["label_joint_indices"], strict=True
    ):
        if int(index) >= 0 and model.joint_names[int(index)] != name:
            raise ValueError("Joint semantic labels do not match the MHR checkpoint")

    preview_frames = np.unique(np.linspace(0, len(frame_indices) - 1, 9).astype(int))
    preview_vertices = []
    native_joints = []
    hand_bounds = []

    with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
        for start in range(0, len(frame_indices), batch_size):
            stop = min(start + batch_size, len(frame_indices))
            chunk = slice(start, stop)
            params = [
                torch.as_tensor(
                    selected[key][chunk], dtype=torch.float32, device=device
                )
                for key in ("pose_params", "scaling_params", "blend_params")
            ]
            global_pose = np.concatenate(
                [
                    hand_poses[chunk, :3, 3],
                    Rotation.from_matrix(hand_poses[chunk, :3, :3]).as_quat(),
                ],
                axis=-1,
            )
            vertices, joints = model(
                *params,
                torch.as_tensor(global_pose, dtype=torch.float32, device=device),
            )
            native_joints.append(joints.cpu().numpy())
            hand_bounds.append(
                torch.stack([vertices.amin(1), vertices.amax(1)], dim=1).cpu().numpy()
            )
            preview_local = preview_frames[
                (preview_frames >= start) & (preview_frames < stop)
            ]
            if len(preview_local):
                preview_vertices.append(vertices[preview_local - start].cpu().numpy())
            loguru.logger.info(f"Decoded MHR frames {stop}/{len(frame_indices)}")
    native_joints = np.concatenate(native_joints)
    qpos_wrist, qpos_finger, keypoints = skeleton_to_keypoints(
        native_joints, hand_poses[:, :3, 3], model.joint_names, palm_poses=palm_poses
    )
    qpos_obj = transform_to_qpos(object_poses)
    n_frames = len(frame_indices)
    inactive_pose = np.zeros((n_frames, 7))
    inactive_pose[:, 3] = 1
    inactive_tips = np.repeat(inactive_pose[:, None], 5, axis=1)
    output_dir = dataset_dir / "processed/pen_spinning/mhr/right/pen_spinning/0"
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "qpos_wrist_right": qpos_wrist,
        "qpos_finger_right": qpos_finger,
        "qpos_obj_right": qpos_obj,
        "qpos_wrist_left": inactive_pose,
        "qpos_finger_left": inactive_tips,
        "qpos_obj_left": inactive_pose.copy(),
        "frame_indices": frame_indices,
        "hand_is_interpolated": hand["is_interpolated"][frame_indices],
        "object_is_interpolated": objects["is_interpolated"][frame_indices],
    }
    arrays.update(
        time=(frame_indices - frame_indices[0]) / source_fps,
        source_time=frame_indices / source_fps,
        frequency=np.array(source_fps),
    )
    for name, values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in converted {name}")
    np.savez_compressed(output_dir / "trajectory_keypoints.npz", **arrays)
    np.savez_compressed(
        output_dir / "mhr_native.npz",
        **selected,
        annotations=hand.get("annotations", np.array("[]")),
        frame_indices=frame_indices,
        joint_names=np.array(model.joint_names),
        joint_states_xyzw=native_joints,
        hand_keypoints=keypoints,
        world_from_capture=transform,
        mhr_root_from_palm=root_from_palm,
        hand_is_interpolated=arrays["hand_is_interpolated"],
        object_is_interpolated=arrays["object_is_interpolated"],
        source_object_transforms=objects["Ts_obj_to_world"][frame_indices],
    )
    np.savez_compressed(
        output_dir / "mhr_preview.npz",
        frame_indices=frame_indices[preview_frames],
        vertices=np.concatenate(preview_vertices),
        faces=hand["faces"],
        keypoints=keypoints[preview_frames],
        object_transforms=object_poses[preview_frames],
        vertex_labels=semantics["vertex_labels"].numpy(),
        face_labels=semantics["face_labels"].numpy(),
        label_names=np.array(semantics["label_names"]),
    )
    mesh_dir = dataset_dir / "processed/pen_spinning/assets/objects/red_pen"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    parts = load_object_parts(source_dir / "model.glb", mesh_scale)
    mesh = trimesh.util.concatenate(parts)
    mesh.export(mesh_dir / "visual.obj", include_texture=False)
    mesh.export(mesh_dir / "visual.glb")
    convex_dir = mesh_dir / "convex"
    convex_dir.mkdir(exist_ok=True)

    for i, part in enumerate(parts):
        part.convex_hull.export(convex_dir / f"{i}.obj")

    mesh_relative = str(mesh_dir.relative_to(dataset_dir))
    source_names = [
        "mhr_hand.py",
        "right_lod1.pth",
        "right_lod1_joint_semantic_labels.pth",
        "right_hand_post_refined.npz",
        "red_pen_refined.npz",
        "model.glb",
    ]
    task_info = {
        "task": "pen_spinning",
        "dataset_name": "pen_spinning",
        "robot_type": "mhr",
        "hand_model": "MHR",
        "mano_fitted": False,
        "embodiment_type": "right",
        "data_id": 0,
        "num_frames": n_frames,
        "source_fps": source_fps,
        "ref_dt": 1 / source_fps,
        "timing_status": "known",
        "frame_stride": 1,
        "calibration_from_selected": False,
        "selected_duration": (len(np.arange(count)[start_frame:end_frame]) - 1) / source_fps,
        "first_source_frame": int(frame_indices[0]),
        "last_source_frame": int(frame_indices[-1]),
        "source_up_axis": "-z",
        "world_from_capture": transform.tolist(),
        "length_unit": "metre",
        "quaternion_order": "wxyz",
        "mesh_scale": mesh_scale,
        "mesh_extents_m": mesh.extents.tolist(),
        "right_object_mesh_dir": mesh_relative,
        "right_object_convex_dir": f"{mesh_relative}/convex",
        "left_object_mesh_dir": None,
        "left_object_convex_dir": None,
        "collision_mesh_method": "one convex hull per transformed GLB node, no support plate",
        "finger_order": list(FINGERS),
        "fingertip_joint_names": [f"r_{finger}_null" for finger in FINGERS],
        "wrist_position_source": "MHR global_pose root translation",
        "wrist_orientation_source": "native root rotation with fixed neutral-palm calibration",
        "mhr_root_from_palm": root_from_palm.tolist(),
        "wrist_pose_mapping": "world_from_capture @ global_pose @ mhr_root_from_palm",
        "wrist_frame_convention": "Shadow right_palm: +Z middle MCP, +Y index side, +X palm normal",
        "contact_guidance": "not estimated; preserve moving contacts for pen spinning",
        "source_dir": str(source_dir),
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in source_names
        },
    }
    (output_dir.parent / "task_info.json").write_text(
        json.dumps(task_info, indent=2) + "\n"
    )
    hand_bounds = np.concatenate(hand_bounds)
    report = {
        "frames": n_frames,
        "duration_seconds": float(arrays["time"][-1]),
        "all_finite": True,
        "quaternion_max_norm_error": float(
            max(
                np.abs(np.linalg.norm(arrays[name][..., 3:], axis=-1) - 1).max()
                for name in arrays
                if name.startswith("qpos_")
            )
        ),
        "interpolated_hand_frames": int(arrays["hand_is_interpolated"].sum()),
        "interpolated_object_frames": int(arrays["object_is_interpolated"].sum()),
        "hand_world_bounds_m": [
            hand_bounds[:, 0].min(0).tolist(),
            hand_bounds[:, 1].max(0).tolist(),
        ],
        "object_mesh_extents_m": mesh.extents.tolist(),
        "mano_fitted": False,
    }
    (output_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    loguru.logger.info(f"Saved {n_frames} native MHR frames to {output_dir}")
