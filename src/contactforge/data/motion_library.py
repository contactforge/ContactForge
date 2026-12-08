import hashlib
from pathlib import Path

import numpy as np
import torch


from contactforge.data.dataset import discover_motions


class MotionLibrary:
    def __init__(self, directory, device):
        self.directory = directory
        entries = directory if isinstance(directory, list) else discover_motions(directory)
        self.names, self.paths = zip(*entries)
        self.paths = tuple(Path(path) for path in self.paths)
        self.count = len(self.paths)
        references, lengths = [], []
        for path in self.paths:
            with np.load(path / 'reference.npz') as archive:
                reference = dict(archive)
            length = len(reference['qpos'])
            if length < 2:
                raise ValueError(f'Trajectory needs at least two frames: {path}')
            lengths.append(length)
            references.append(reference)
        frequencies = [float(ref.get('frequency', 400.0)) for ref in references]
        if len(set(frequencies)) != 1:
            raise ValueError('All trajectories must use the same reference frequency')
        self.frequency = frequencies[0]
        self.lengths = torch.tensor(lengths, device=device, dtype=torch.long)
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.ends = self.starts + self.lengths - 1
        self.frame_motion = torch.repeat_interleave(
            torch.arange(self.count, device=device), self.lengths
        )
        self.frame_end = self.ends[self.frame_motion]
        self.qpos = torch.tensor(
            np.concatenate([ref['qpos'] for ref in references]), device=device, dtype=torch.float32
        )
        self.qvel = torch.tensor(
            np.concatenate([ref['qvel'] for ref in references]), device=device, dtype=torch.float32
        )
        self.source_frames = [ref.get('frame_indices') for ref in references]
        self.metadata = [
            dict(
                name=name,
                path=str(path),
                frames=length,
                offset=int(offset),
                reference_sha256=hashlib.sha256((path / 'reference.npz').read_bytes()).hexdigest(),
            )
            for name, path, length, offset in zip(
                self.names, self.paths, lengths, self.starts.cpu()
            )
        ]

    def labels(self, filename, names, key, device, dtype):
        values = []
        for path, frames in zip(self.paths, self.source_frames):
            with np.load(path / filename) as labels:
                if labels['names'].tolist() != list(names):
                    raise ValueError(f'Contact region order differs: {path}')
                np.testing.assert_array_equal(labels['frame_indices'], frames)
                values.append(labels[key])
        return torch.tensor(np.concatenate(values), device=device, dtype=dtype).contiguous()

    def motion_ids(self, frames):
        return self.frame_motion[frames.clamp(0, len(self.qpos) - 1)]

    def local_frames(self, frames):
        return frames - self.starts[self.motion_ids(frames)]

    def advance(self, frames, steps=1):
        return torch.minimum(frames + steps, self.frame_end[frames])


def model_signature(model, include_collision_hulls=False):
    digest = hashlib.sha256()
    fields = (
        'jnt_type',
        'jnt_bodyid',
        'jnt_pos',
        'jnt_axis',
        'jnt_range',
        'jnt_limited',
        'body_parentid',
        'body_mass',
        'body_inertia',
        'body_ipos',
        'body_iquat',
        'geom_type',
        'geom_bodyid',
        'geom_dataid',
        'geom_pos',
        'geom_quat',
        'geom_size',
        'geom_friction',
        'geom_contype',
        'geom_conaffinity',
        'geom_solref',
        'geom_solimp',
        'geom_condim',
        'geom_margin',
        'geom_gap',
        'mesh_vert',
        'mesh_face',
        'mesh_vertadr',
        'mesh_faceadr',
        'mesh_vertnum',
        'mesh_facenum',
        'dof_damping',
        'dof_armature',
        'dof_frictionloss',
        'actuator_trntype',
        'actuator_trnid',
        'actuator_gear',
        'actuator_gainprm',
        'actuator_biasprm',
        'actuator_dynprm',
        'actuator_ctrlrange',
        'actuator_forcerange',
        'actuator_ctrllimited',
        'actuator_forcelimited',
        'tendon_adr',
        'tendon_num',
        'wrap_type',
        'wrap_objid',
        'wrap_prm',
        'pair_geom1',
        'pair_geom2',
        'pair_friction',
        'pair_solref',
        'pair_solimp',
        'exclude_signature',
        'eq_type',
        'eq_obj1id',
        'eq_obj2id',
        'eq_data',
        'site_bodyid',
        'site_pos',
        'site_quat',
    )
    if include_collision_hulls:
        fields += ('mesh_graphadr', 'mesh_graph')
    for name in fields:
        value = np.asarray(getattr(model, name))
        digest.update(str((name, value.shape)).encode())
        digest.update(value.tobytes())
    k = int((model.jnt_type == 0).sum())
    for value in (
        model.body_pos[:-k],
        model.body_quat[:-k],
        model.qpos0[: -7 * k],
        model.names,
        np.array([model.opt.timestep]),
        model.opt.gravity,
    ):
        digest.update(value if isinstance(value, bytes) else np.asarray(value).tobytes())
    return digest.hexdigest()


def same_surfaces(first, other):
    with (
        np.load(first / 'semantic_surfaces20.npz') as a,
        np.load(other / 'semantic_surfaces20.npz') as b,
    ):
        return set(a.files) == set(b.files) and all(
            np.array_equal(a[key], b[key]) for key in a.files
        )
