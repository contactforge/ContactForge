import hashlib
import json
from pathlib import Path

import numpy as np
from contactforge.tasks.contact.state import DEFAULT_CUTOFF, add_contact_labels

FILES = ('semantic_contacts_20.npz', 'ik_segment_contacts.npz')
ROOT = Path(__file__).resolve().parents[1]


def contact_file(root, raw):
    raw = Path(raw)
    return Path(root) / f'{raw.parent.name}__{raw.name}.npz'


def source_signature(raw):
    from capture.prepare import resolve_symmetries

    raw = Path(raw).resolve()
    objects = sorted((raw / 'object_pose').glob('*.npz'))
    if len(objects) != 1:
        raise ValueError(f'Expected one object pose archive: {raw}')
    inputs = [
        raw / 'hand_reconstruction/right_hand.npz',
        objects[0],
        objects[0].with_suffix('.glb'),
        resolve_symmetries(raw, objects[0].stem),
    ]
    from contactforge.preprocessing import table_alignment

    table_path = raw / 'table_alignment.json'
    if table_path.is_file():
        inputs.append(table_path)
    inputs += [
        ROOT / 'assets/mhr' / name
        for name in ('mhr_hand.py', 'right_lod1.pth', 'right_lod1_joint_semantic_labels.pth')
    ]
    sources = [
        Path(__file__).with_name(name)
        for name in ('contacts.py', 'mhr.py', 'prepare.py', 'contact_cache.py')
    ]
    sources.append(Path(table_alignment.__file__))
    return dict(
        inputs={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in inputs},
        code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )


def matches(path, signature):
    path = Path(path)
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive['metadata']))['signature'] == signature


def refresh_strengths(path, cutoff):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if (
            'contact_strength' in archive
            and 'segment15_contact_strength' in archive
            and float(archive['contact_cutoff_m']) == cutoff
        ):
            return
        values = dict(archive)
    add_contact_labels(values, cutoff)
    from contactforge.tasks.contact.state import contact_strength

    values['segment15_contact_strength'] = contact_strength(values['segment15_distance'], cutoff)
    metadata = json.loads(str(values['metadata']))
    metadata.update(format_version=2, contact_encoding='clip(1-distance/contact_cutoff_m, 0, 1)')
    values['metadata'] = np.array(json.dumps(metadata, ensure_ascii=False))
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def save_contacts(human, path, signature, metadata, cutoff=DEFAULT_CUTOFF):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {}
    for name, prefix in zip(FILES, ('', 'segment15_')):
        with np.load(Path(human) / name) as archive:
            if prefix:
                np.testing.assert_array_equal(archive['frame_indices'], values['frame_indices'])
            labels = add_contact_labels(dict(archive), cutoff)
            for key, value in labels.items():
                if prefix and key in ('frame_indices', 'contact_cutoff_m'):
                    continue
                values[prefix + key] = value
    frames = values['frame_indices']
    info = dict(
        format_version=2,
        signature=signature,
        frequency=400,
        frames=len(frames),
        first_frame=int(frames[0]),
        last_frame=int(frames[-1]),
        coordinate_frame='world_alignment(z_offset) applied to capture coordinates',
        distance_units='metres',
        contact_encoding='clip(1-distance/contact_cutoff_m, 0, 1)',
        z_offset=metadata['z_offset'],
    )
    values['frequency'] = np.array(400.0)
    values['metadata'] = np.array(json.dumps(info, ensure_ascii=False))
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def restore_contacts(path, human, cutoff=DEFAULT_CUTOFF):
    refresh_strengths(path, cutoff)
    human = Path(human)
    with np.load(human / 'mhr_native.npz') as archive:
        requested = archive['frame_indices']
    selected = {}
    with np.load(path, allow_pickle=False) as archive:
        frames = archive['frame_indices']
        indices = np.searchsorted(frames, requested)
        if np.any(indices >= len(frames)) or not np.array_equal(frames[indices], requested):
            raise ValueError('Cached contacts do not cover the requested source frames')
        for name, prefix in zip(FILES, ('', 'segment15_')):
            selected[name] = {
                key: archive[prefix + key] if key == 'names' else archive[prefix + key][indices]
                for key in ('names', 'contact', 'world', 'normal', 'distance')
            }
            selected[name]['frame_indices'] = requested
            add_contact_labels(selected[name], cutoff)
    for name, values in selected.items():
        np.savez_compressed(human / name, **values)
