import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import trimesh
from capture import mhr
from capture.contacts import extract_contact_sets
from capture.motion import export_mhr_motion
from contactforge.tasks.contact.state import DEFAULT_CUTOFF

ROOT = Path(__file__).resolve().parents[1]
HUMAN = Path('dataset/processed/pen_spinning/mhr/right/pen_spinning/0')
MESH = Path('dataset/processed/pen_spinning/assets/objects/red_pen')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def resolve_symmetries(raw, object_name):
    from contactforge.tasks.symmetry import AxialSymmetry

    candidates = [
        ROOT.parent / 'configs/objects' / object_name / 'symmetries.json',
        raw / 'object_pose' / (object_name + '.symmetries.json'),
        raw / 'object_pose' / 'symmetries.json',
        raw / 'symmetries.json',
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            'Supply object symmetries.json in the capture or preprocessing/configs/objects'
        )
    AxialSymmetry(path)
    return path.resolve()


def normalize_raw(raw, destination, device):
    destination.mkdir(parents=True)
    candidates = sorted((raw / 'object_pose').glob('*.npz'))
    if len(candidates) != 1:
        raise ValueError('The capture must contain exactly one object pose archive')
    object_path = candidates[0]
    symmetry_path = resolve_symmetries(raw, object_path.stem)
    shutil.copy2(symmetry_path, destination / 'symmetries.json')
    mesh_path = object_path.with_suffix('.glb')
    hand_path = raw / 'hand_reconstruction/right_hand.npz'
    for name in ('mhr_hand.py', 'right_lod1.pth', 'right_lod1_joint_semantic_labels.pth'):
        shutil.copy2(ROOT / 'assets/mhr' / name, destination / name)
    model = mhr.load_mhr_model(destination, device)
    with np.load(hand_path) as a:
        hand = dict(a)
    with np.load(object_path) as a:
        obj = dict(a)
    count = len(hand['global_pose'])
    missing = []
    if 'faces' not in hand:
        hand['faces'] = model.faces.cpu().numpy()
        missing.append(
            'faces supplied from matching bundled MHR checkpoint; input had no topology field'
        )
    for name, value in [('hand', hand), ('object', obj)]:
        if 'is_interpolated' not in value:
            value['is_interpolated'] = np.zeros(count, dtype=bool)
            missing.append(
                name + ' interpolation flag unavailable; placeholder false, not a quality guarantee'
            )
    np.savez_compressed(destination / 'right_hand_post_refined.npz', **hand)
    np.savez_compressed(destination / 'red_pen_refined.npz', **obj)
    shutil.copy2(mesh_path, destination / 'model.glb')

    sources = [hand_path, object_path, mesh_path, symmetry_path]
    audit = dict(
        raw_directory=str(raw),
        object_name=object_path.stem,
        frames=count,
        original_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        optional_fields=missing,
        pose_parameters_unchanged=True,
        symmetries_source=str(symmetry_path),
    )
    write_json(destination / 'raw_mapping.json', audit)
    return obj, audit


def prepare_capture(
    raw, work, device, *, contacts_root=None, start_frame=None, max_frames=None, contact_cutoff=None
):
    objects, raw_audit = normalize_raw(raw, work / 'raw', device)
    parts = mhr.load_object_parts(work / 'raw/model.glb', 1.0)
    extent = trimesh.util.concatenate(parts).extents
    scale = 0.001 if max(extent) > 10 else 1.0
    from contactforge.preprocessing.table_alignment import capture_table

    table = capture_table(raw)
    z_offset = table['alignment_z_offset_m']
    write_json(work / 'table_alignment.json', table)
    if 'IK_WORLD_Z_OFFSET' in os.environ:
        z_offset = float(os.environ['IK_WORLD_Z_OFFSET'])
    start = int(os.environ.get('IK_START_FRAME', '0')) if start_frame is None else start_frame
    count = int(os.environ.get('IK_MAX_FRAMES', '0')) if max_frames is None else max_frames
    if contact_cutoff is None:
        contact_cutoff = float(os.environ.get('IK_CONTACT_CUTOFF_M', str(DEFAULT_CUTOFF)))
    cache_path, signature = None, None
    if contacts_root and 'IK_WORLD_Z_OFFSET' not in os.environ:
        from capture.contact_cache import (
            contact_file,
            matches,
            restore_contacts,
            save_contacts,
            source_signature,
        )

        cache_path = contact_file(contacts_root, raw)
        signature = source_signature(raw)

        if not matches(cache_path, signature) and (start or count):
            import tempfile

            with tempfile.TemporaryDirectory(prefix='mhr-full-contact-') as temporary:
                prepare_capture(
                    raw,
                    Path(temporary),
                    device,
                    contacts_root=contacts_root,
                    start_frame=0,
                    max_frames=0,
                    contact_cutoff=contact_cutoff,
                )
    mhr.decode(
        work / 'raw',
        dataset_dir=work / 'dataset',
        z_offset=z_offset,
        start_frame=start,
        end_frame=start + count if count else None,
        mesh_scale=scale,
        device=device,
    )
    human = work / HUMAN
    cached = False
    if cache_path is not None and matches(cache_path, signature):
        restore_contacts(cache_path, human, contact_cutoff)
        cached = True
        print(f'Reusing MHR contact labels: {cache_path}', flush=True)
    if not cached:
        extract_contact_sets(human, device=device, cutoff=contact_cutoff)
        if cache_path is not None:
            save_contacts(human, cache_path, signature, {'z_offset': z_offset}, contact_cutoff)
            print(f'Saved reusable MHR contact labels: {cache_path}', flush=True)
    motion_dir = work / 'motion'
    export_mhr_motion(human, motion_dir)
    return dict(
        raw_audit=raw_audit,
        mesh_scale=scale,
        z_offset=z_offset,
        start=start,
        device=device,
        contacts_reused=cached,
        table_alignment=table,
    )
