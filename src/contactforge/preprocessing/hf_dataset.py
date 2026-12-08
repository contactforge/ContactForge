import hashlib
import json
from pathlib import Path

import numpy as np


def validate_capture(root, record, hashes=True):
    raw = Path(root) / record['capture_sequence']
    required = [item['source'] for item in record['annotation']['files']]
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        return missing
    count = record['annotation']['source_frame_count']
    for filename, expected in record['expected_arrays'].items():
        with np.load(raw / filename, allow_pickle=False) as archive:
            for key, digest in expected.items():
                value = archive[key]
                if len(value) != count:
                    raise ValueError(
                        f'{record["name"]}: {filename}/{key} has {len(value)} frames; expected {count}'
                    )
                if hashes and hashlib.sha256(value.tobytes()).hexdigest() != digest:
                    raise ValueError(
                        f'{record["name"]}: {filename}/{key} differs from the reviewed capture'
                    )
    if hashes:
        for filename, digest in record['mesh_sha256'].items():
            import trimesh

            scene = trimesh.load(raw / filename, force='scene')
            mesh = scene.to_mesh()
            actual = dict(
                vertices=hashlib.sha256(mesh.vertices.tobytes()).hexdigest(),
                faces=hashlib.sha256(mesh.faces.tobytes()).hexdigest(),
                vertex_count=len(mesh.vertices),
                face_count=len(mesh.faces),
            )
            if actual != digest:
                raise ValueError(f'{record["name"]}: {filename} differs from the reviewed mesh')
    return []


def load_capture_segment(annotation):
    annotation = Path(annotation).resolve()
    metadata = json.loads(annotation.read_text())
    source = (annotation.parent / metadata['source_directory']).resolve()
    first, stop = metadata['start_frame'], metadata['end_frame'] + 1
    arrays, assets = {}, {}
    for item in metadata['files']:
        path = source / item['source']
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                arrays[item['target']] = {
                    key: archive[key][first:stop] for key in item['fields'] if key in archive
                }
        else:
            assets[item['target']] = path
    return dict(metadata=metadata, arrays=arrays, assets=assets)
