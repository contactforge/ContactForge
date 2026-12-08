import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from contactforge.preprocessing.vertex_contact_geometry import (
    VertexDistances,
    hysteresis,
    load_object_mesh,
)


def sampled_contacts(raw, object_file, frames, assets, device, batch_frames=128):
    raw, assets = Path(raw), Path(assets)
    spec = importlib.util.spec_from_file_location('contactforge_mhr', assets / 'mhr_hand.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MHRHand.from_file(str(assets / 'right_lod1.pth'), device=device).eval()
    if model.num_vertices != 2377:
        raise ValueError('Expected the 2377-vertex MHR model')
    end = int(frames[-1]) + 1
    with np.load(raw / 'hand_reconstruction/right_hand.npz') as hand:
        values = {
            key: hand[key][:end].astype(np.float32)
            for key in ['pose_params', 'scaling_params', 'blend_params']
        }
        pose = hand['global_pose'][:end]
    values['root'] = np.column_stack(
        (pose[:, :3, 3], Rotation.from_matrix(pose[:, :3, :3]).as_quat())
    ).astype(np.float32)
    with np.load(raw / object_file) as objects:
        poses = objects['Ts_obj_to_world'][:end]
    query = VertexDistances(
        load_object_mesh((raw / object_file).with_suffix('.glb')), device=device
    )
    result = np.empty((len(frames), 2377), dtype=bool)
    state = None
    with torch.inference_mode(), torch.compiler.set_stance('force_eager'):
        for first in range(0, end, batch_frames):
            last = min(first + batch_frames, end)
            parameters = [
                torch.as_tensor(values[k][first:last], device=device)
                for k in ['pose_params', 'scaling_params', 'blend_params', 'root']
            ]
            world, _ = model(*parameters)
            obj = torch.as_tensor(poses[first:last], device=device, dtype=world.dtype)
            local = torch.bmm(world - obj[:, None, :3, 3], obj[:, :3, :3]).contiguous()
            labels, state = hysteresis(query.query(local).cpu().numpy(), initial=state)
            selected = np.flatnonzero((frames >= first) & (frames < last))
            result[selected] = labels[frames[selected] - first]
    return result
