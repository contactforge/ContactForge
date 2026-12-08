import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def materialize_segment(directory, output):
    directory, output = Path(directory), Path(output)
    annotation = directory if directory.is_file() else directory / 'segment.json'
    metadata = json.loads(annotation.read_text())
    source = (annotation.parent / metadata['source_directory']).resolve()
    from contactforge.preprocessing.table_alignment import capture_table, write_table

    table = metadata.get('table_alignment') or capture_table(source)
    if 'start_frame' not in metadata:
        if len(metadata.get('intervals', [])) != 1:
            raise ValueError('Materialize each selected interval as a separate clip')
        metadata.update(metadata['intervals'][0])
    if 'source_frame_count' not in metadata:
        with np.load(source / 'hand_reconstruction/right_hand.npz') as hand:
            metadata['source_frame_count'] = len(hand['global_pose'])
    if metadata['fps'] != 400:
        raise ValueError('MHR capture decoding currently requires native 400 Hz segments')
    start = metadata['start_frame']
    stop = metadata['end_frame'] + int(metadata['end_inclusive'])
    if not 0 <= start < stop <= metadata['source_frame_count']:
        raise ValueError('Segment frame range is outside its source capture')
    inputs = [annotation] + [source / item['source'] for item in metadata['files']]
    inputs += sorted((source / 'object_pose').glob('*.json'))
    if (source / 'table_alignment.json').is_file():
        inputs.append(source / 'table_alignment.json')
    signature = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    marker = output / 'segment_source.json'
    if marker.is_file() and json.loads(marker.read_text())['signature'] != signature:
        version = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        output = output.with_name(output.name + '__' + version)
        marker = output / 'segment_source.json'
    if marker.is_file():
        if json.loads(marker.read_text())['signature'] != signature:
            raise ValueError(f'Segment cache identity differs: {output}')
        write_table(output, table)
        return output
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Incomplete segment export; move it aside before retrying: {output}')
    output.mkdir(parents=True, exist_ok=True)
    for item in metadata['files']:
        origin, destination = source / item['source'], output / item['target']
        destination.parent.mkdir(parents=True, exist_ok=True)
        if origin.suffix == '.npz':
            with np.load(origin, allow_pickle=False) as archive:
                values = {
                    name: value[start:stop]
                    if name not in ('faces', 'triangles')
                    and name in (item.get('fields') or archive.files)
                    and value.ndim
                    and value.shape[0] == metadata['source_frame_count']
                    else value
                    for name, value in archive.items()
                }
            np.savez_compressed(destination, **values)
        elif destination.name == 'frame_range.json':
            destination.write_text(
                json.dumps(dict(start_frame=0, end_frame=stop - start - 1)) + '\n'
            )
        else:
            shutil.copy2(origin, destination)
    for origin in (source / 'object_pose').glob('*.json'):
        shutil.copy2(origin, output / 'object_pose' / origin.name)
    for name, value in metadata.get('object_metadata', {}).items():
        (output / 'object_pose' / name).write_text(json.dumps(value, indent=2) + '\n')
    with np.load(output / 'hand_reconstruction/right_hand.npz') as hand:
        if len(hand['global_pose']) != stop - start:
            raise ValueError('Segment did not produce the requested number of hand frames')
    write_table(output, table)
    marker.write_text(
        json.dumps(dict(signature=signature, segment=metadata, table_alignment=table), indent=2)
        + '\n'
    )
    return output
