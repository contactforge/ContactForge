import hashlib

import numpy as np
import torch

from contactforge.utils.torch_ops import geometry_matmul


class VertexContact:
    def __init__(self, model, object_query, device, mapping_path, count=2377):
        self.object_query = object_query
        self.device = torch.device(device)
        if not mapping_path:
            raise FileNotFoundError('Set contact_point_map to the generated MHR-to-robot mapping')
        with np.load(mapping_path, allow_pickle=False) as mapping:
            points = np.asarray(mapping['points_local_m'], dtype=np.float32)
            names = mapping['body_names'].astype(str)
            point_ids = mapping['point_ids']
            supervision = mapping['supervision_mask'].astype(bool) if 'supervision_mask' in mapping else np.ones(count, bool)
        if points.shape != (count, 3) or names.shape != (count,) or point_ids.shape != (count,):
            raise ValueError(f'Mapping must contain {count} ordered body-local points')
        if not np.isfinite(points).all() or len(np.unique(point_ids)) != count:
            raise ValueError('Mapping points must be finite and point IDs unique')
        bodies = np.array([model.body(name).id for name in names], dtype=np.int64)
        object_bodies = set(model.geom_bodyid[object_query.object_geoms].tolist())
        if any(body == 0 or body in object_bodies for body in bodies):
            raise ValueError('Mapped points must belong to hand bodies')
        self.layout = [dict(body=name, points=int((names == name).sum()))
                       for name in dict.fromkeys(names.tolist())]
        digest = hashlib.sha256()
        digest.update(supervision.tobytes())
        for name, point_id, point in zip(names, point_ids, points):
            digest.update(f'{name}:{point_id}\n'.encode())
            digest.update(point.tobytes())
        self.signature = digest.hexdigest()
        self.points = torch.tensor(points, device=device)
        self.bodies = torch.tensor(bodies, device=device)
        self.mapped_bodies = self.bodies.to(torch.int32)
        self.count = count
        self.point_ids = point_ids.copy()
        self.supervision_mask = torch.tensor(supervision, device=device, dtype=torch.bool)

    @torch.compiler.disable
    @torch.no_grad()
    def distances(self, state, kin, poses=None):
        shape = state[4].shape[:-1]
        positions, rotations = kin(state[4]) if poses is None else poses
        positions = positions.reshape(-1, positions.shape[-2], 3)
        rotations = rotations.reshape(-1, rotations.shape[-3], 3, 3)
        return self.object_query.mapped_distances(
            self.points, self.mapped_bodies, positions, rotations,
            state[0].reshape(-1, 3), state[1].reshape(-1, 3, 3),
        ).reshape(*shape, self.count)


@torch.no_grad()
def world_model_state(task, state):
    if not getattr(task.cfg, 'wm_vertex_contact', False):
        return state
    if state[6].shape[-1] == task.wm_contact_dim:
        return state
    shape = state[4].shape[:-1]
    count = state[4].numel() // state[4].shape[-1]
    flat = tuple(value.reshape(count, *value.shape[len(shape):]) for value in state)
    distances = []
    for offset in range(0, len(flat[4]), 4096):
        chunk = tuple(value[offset:offset+4096] for value in flat)
        distances.append(task.vertex_contact_query().distances(chunk, task.kin))
    distance = torch.cat(distances).reshape(*shape, -1)
    return (*state[:6], distance)


@torch.no_grad()
def world_model_window(task, window):
    from contactforge.utils.geometry import flatten_state, unflatten_state
    if not getattr(task.cfg, 'wm_vertex_contact', False):
        return window
    width = 13 + 2 * task.num_joints + task.wm_contact_dim
    if window['s'].shape[-1] == width:
        return window
    window = dict(window)
    for key in ('s', 's1'):
        window[key] = flatten_state(world_model_state(task, unflatten_state(
            window[key], contact_dim=0)))
    return window


def contact_distances(task, state, poses=None):
    if state[6].shape[-1] == task.wm_contact_dim:
        return state[6]
    return task.vertex_contact_query().distances(state, task.kin, poses)


def load_mhr_contacts(motions, point_ids, device, filename):
    values = []
    for path, frames, length in zip(motions.paths, motions.source_frames, motions.lengths.cpu().tolist()):
        with np.load(path / filename, allow_pickle=False) as labels:
            np.testing.assert_array_equal(labels['point_ids'], point_ids)
            np.testing.assert_array_equal(labels['frame_indices'], frames)
            contact = labels['contact']
            if contact.shape != (length, len(point_ids)) or not np.isin(contact, [0, 1]).all():
                raise ValueError(f'MHR contact labels must be binary [frames, points]: {path}')
            values.append(contact.astype(bool))
    return torch.tensor(np.concatenate(values), device=device, dtype=torch.bool)


def policy_contact(distance, cfg):
    return (distance > -cfg.penetration_tolerance) & (distance < cfg.unexpected_contact_distance)


def reference_cost(task, state, frames):
    cutoff = task.cfg.contact_cutoff_m
    target = task.vertex_reference_distances[frames].clamp(-cutoff, cutoff) / cutoff
    predicted = contact_distances(task, state).clamp(-cutoff, cutoff) / cutoff
    return ((predicted - target) / 2).square().mean(-1)


def contact_components(task, state, frames, poses=None):
    distance = contact_distances(task, state, poses)
    labels = task.vertex_reference_contact[frames] & task.vertex_supervision_mask
    quality = 1 / (1 + (distance / task.cfg.contact_gap_std).square())
    score = (quality * labels).sum(-1) / labels.sum(-1).clamp_min(1)

    zero = torch.zeros_like(score)
    return labels, distance, score, zero, zero
