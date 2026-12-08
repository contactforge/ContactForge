import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def crop_reference(source, destination, origin, annotation):
    source, destination = Path(source), Path(destination)
    with np.load(source / 'reference.npz') as data:
        reference = dict(data)
    first, last = annotation['start_frame'], annotation['end_frame']
    hz = float(reference['frequency'])
    absolute = origin + reference['frame_indices']
    physical_frames = origin + reference['time'] * 400
    indices = np.flatnonzero(
        (absolute >= first)
        & (absolute <= last)
        & (physical_frames >= first - 1e-7)
        & (physical_frames <= last + 1e-7)
    )
    if len(indices) < 2:
        raise ValueError('Reviewed interval has fewer than two reference frames')
    shutil.copytree(source, destination, symlinks=False, ignore=shutil.ignore_patterns('_work'))
    length = len(reference['qpos'])
    values = {k: (v[indices] if v.ndim and len(v) == length else v) for k, v in reference.items()}
    values.update(time=np.arange(len(indices)) / hz, source_frame_indices=absolute[indices])
    np.savez_compressed(destination / 'reference.npz', **values)
    for name in ['contact_labels.npz', 'contact_labels20.npz', 'mhr_contact_labels2377.npz']:
        if not (source / name).is_file():
            continue
        with np.load(source / name) as data:
            labels = {
                k: (
                    v[indices]
                    if k not in ('names', 'point_ids') and v.ndim and len(v) == length
                    else v
                )
                for k, v in data.items()
            }
        np.savez_compressed(destination / name, **labels)
    digest = hashlib.sha256((destination / 'reference.npz').read_bytes()).hexdigest()
    for name in [
        'resampling.json',
        'validation.json',
        'contact_labels.json',
        'contact_labels20.json',
        'mhr_contact_labels2377.json',
    ]:
        path = destination / name
        if path.is_file():
            path.rename(destination / ('source_' + name))
    audit = dict(
        source_reference=str(source.resolve()),
        source_reference_sha256=hashlib.sha256((source / 'reference.npz').read_bytes()).hexdigest(),
        reference_sha256=digest,
        frames=len(indices),
        source_reference_rows=indices.tolist(),
        first_original_frame=int(absolute[indices[0]]),
        last_original_frame=int(absolute[indices[-1]]),
        requested_start_frame=first,
        requested_end_frame=last,
        frequency=hz,
        finite=bool(np.isfinite(values['qpos']).all() and np.isfinite(values['qvel']).all()),
    )
    if not audit['finite']:
        raise ValueError('Nonfinite reviewed reference')
    (destination / 'crop_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    manifest = json.loads((destination / 'manifest.json').read_text())
    manifest.update(reference_sha256=digest, reference_export_sha256=digest, reviewed_crop=audit)
    manifest.update(
        frames=len(indices),
        duration_seconds=(len(indices) - 1) / hz,
        first_source_frame=int(values['frame_indices'][0]),
        last_source_frame=int(values['frame_indices'][-1]),
        full_capture=False,
    )
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return indices
