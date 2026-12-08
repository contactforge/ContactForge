# Copyright (c) Meta Platforms, Inc. and affiliates.

# Licensed under the license in the repository root.


import json
from pathlib import Path
import time

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from capture.mhr import FINGERS, load_mhr_model, transform_to_qpos
from contactforge.tasks.contact.state import DEFAULT_CUTOFF, contact_strength


def extract_contact_sets(data_dir: Path, device="cpu", batch_size=128, cutoff=DEFAULT_CUTOFF):
    return _extract_contacts(
        data_dir,
        [
            (False, data_dir / 'ik_segment_contacts.npz'),
            (True, data_dir / 'semantic_contacts_20.npz'),
        ],
        device,
        batch_size,
        cutoff,
    )


def _extract_contacts(data_dir, layouts, device, batch_size, cutoff):
    if batch_size < 1:
        raise ValueError('Contact batch size must be positive')
    began = time.monotonic()
    info = json.loads((data_dir.parent / "task_info.json").read_text())
    native = np.load(data_dir / "mhr_native.npz")
    reference = np.load(data_dir / "trajectory_keypoints.npz")
    source = Path(info["source_dir"])
    model = load_mhr_model(source, device)
    labels = torch.load(
        source / "right_lod1_joint_semantic_labels.pth",
        map_location="cpu",
        weights_only=True,
    )
    vertex_labels = labels["vertex_labels"].numpy()
    groups, unique, outputs = [], {}, []
    for separate_tip, path in layouts:
        names, indices = [], []
        for finger in FINGERS:
            for segment in (1, 2, 3, "null") if separate_tip else (1, 2, 3):
                regions = [f"{finger}_{segment}"]
                if segment == 3 and not separate_tip:
                    regions.append(f"{finger}_null")
                key = tuple(regions)
                if key not in unique:
                    group = np.flatnonzero(
                        np.isin(vertex_labels, [labels['label_names'].index(k) for k in regions])
                    )
                    if not len(group):
                        raise ValueError(f'Empty MHR contact region: {key}')
                    unique[key] = len(groups)
                    groups.append(group)
                names.append(f'{finger}_{segment}')
                indices.append(unique[key])
        outputs.append((path, names, indices))
    mesh = trimesh.load(
        data_dir.parents[5] / info["right_object_mesh_dir"] / "visual.obj", force="mesh"
    )
    samples, _ = trimesh.sample.sample_surface(mesh, 50000, seed=0)
    tree = cKDTree(np.concatenate([samples, mesh.vertices]))
    root = transform_to_qpos(native["world_from_capture"] @ native["global_pose"])[
        :, [0, 1, 2, 4, 5, 6, 3]
    ]
    obj = reference["qpos_obj_right"]
    rotation = Rotation.from_quat(obj[:, [4, 5, 6, 3]]).as_matrix()
    n = len(root)
    distance = np.empty((n, len(groups)))
    local_target = np.empty((n, len(groups), 3))
    local_normal = np.empty_like(local_target)
    with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            params = [
                torch.as_tensor(native[k][start:stop], dtype=torch.float32, device=device)
                for k in ("pose_params", "scaling_params", "blend_params")
            ]
            vertices, _ = model(
                *params,
                torch.as_tensor(root[start:stop], dtype=torch.float32, device=device),
            )
            local = np.einsum(
                "bvi,bij->bvj",
                vertices.cpu().numpy() - obj[start:stop, None, :3],
                rotation[start:stop],
            )

            approx_all = tree.query(local.reshape(-1, 3))[0].reshape(local.shape[:2])
            nearest_batch, centroid_batch = [], []
            for group in groups:
                points = local[:, group]
                approx = approx_all[:, group]
                nearest = points[np.arange(stop - start), approx.argmin(1)]
                weights = np.exp(-(approx - approx.min(1, keepdims=True)) / 0.001)
                centroid = (points * weights[..., None]).sum(1) / weights.sum(1)[:, None]
                nearest_batch.append(nearest)
                centroid_batch.append(centroid)
            nearest = np.stack(nearest_batch, axis=1)
            centroid = np.stack(centroid_batch, axis=1)
            _, gap, _ = trimesh.proximity.closest_point(mesh, nearest.reshape(-1, 3))
            target, _, face = trimesh.proximity.closest_point(mesh, centroid.reshape(-1, 3))
            distance[start:stop] = gap.reshape(stop - start, -1)
            local_target[start:stop] = target.reshape(stop - start, -1, 3)
            local_normal[start:stop] = mesh.face_normals[face].reshape(stop - start, -1, 3)
            print(f"Segment contacts {stop}/{n}", flush=True)
    contact = np.zeros((n, len(groups)), dtype=bool)
    for i in range(n):
        previous = contact[i - 1] if i else np.zeros(len(groups), dtype=bool)
        contact[i] = distance[i] < np.where(previous, 0.005, 0.003)
    world = np.einsum("bij,bfj->bfi", rotation, local_target) + obj[:, None, :3]
    normal = np.einsum("bij,bfj->bfi", rotation, local_normal)
    for path, names, indices in outputs:
        np.savez_compressed(
            path,
            names=names,
            contact=contact[:, indices],
            contact_strength=contact_strength(distance[:, indices], cutoff),
            contact_cutoff_m=np.array(cutoff),
            world=world[:, indices],
            normal=normal[:, indices],
            distance=distance[:, indices],
            frame_indices=native['frame_indices'],
        )
    (data_dir / 'contact_extraction.json').write_text(
        json.dumps(
            dict(
                frames=n,
                mhr_device=str(device),
                mesh_query_device='cpu',
                decoding_passes=1,
                unique_regions=len(groups),
                output_regions=[len(names) for _, names, _ in outputs],
                elapsed_s=time.monotonic() - began,
            ),
            indent=2,
        )
        + '\n'
    )
    native.close()
    reference.close()
    return [path for path, _, _ in outputs]
