import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

SCHEMA = 'capture_table_plane_v1'


def write_table(directory, value):
    path = Path(directory) / 'table_alignment.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def capture_table(directory):
    directory = Path(directory).resolve()
    sidecar = directory / 'table_alignment.json'
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text())
        if saved.get('schema') == SCHEMA:
            return saved
    marker = directory / 'segment_source.json'
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if saved.get('table_alignment', {}).get('schema') == SCHEMA:
            return saved['table_alignment']
        objects = [Path(p) for p in saved['signature'] if '/object_pose/' in p and p.endswith('.npz')]
        if not objects:
            raise ValueError(f'Cropped capture has no full-recording table provenance: {directory}')
        full = objects[0].parent.parent.resolve()
        if full == directory:
            raise ValueError(f'Cannot infer a cropped table from its first frame: {directory}')
        return capture_table(full)
    rotation = np.diag([1., -1., -1.])
    bottoms, inputs, first_extrapolated = [], {}, {}
    for obj in sorted((directory / 'object_pose').glob('*.npz')):
        mesh_path = obj.with_suffix('.glb')
        scene = trimesh.load(mesh_path, force='scene')
        vertices = []
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy(); mesh.apply_transform(transform)
            vertices.append(mesh.vertices)
        vertices = np.concatenate(vertices)
        scale = .001 if np.ptp(vertices, axis=0).max() > 10 else 1.
        with np.load(obj) as archive:
            pose = archive['Ts_obj_to_world'][0]
            first_extrapolated[obj.stem] = bool(archive['is_extrapolated'][0]) if 'is_extrapolated' in archive else None
        world = vertices * scale @ (rotation @ pose[:3, :3]).T + rotation @ pose[:3, 3]
        bottoms.append(float(world[:, 2].min()))
        inputs.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (obj, mesh_path)})
    if not bottoms:
        raise ValueError(f'No original object trajectory to define table: {directory}')
    offset = -min(bottoms)
    world = np.eye(4); world[:3, :3] = rotation; world[2, 3] = offset
    return dict(schema=SCHEMA, source_capture=str(directory), source_frame=0,
        basis='full_capture_frame0_object_support', independently_measured=False,
        plane_capture=dict(point_m=[0., 0., offset], normal=[0., 0., -1.]),
        canonical_world_from_capture=world.tolist(), alignment_z_offset_m=offset,
        source_object_sha256=inputs, source_first_extrapolated=first_extrapolated,
        note='Infer once from the full recording, never from a cropped first frame; preserve this plane through all crops.')


def plane_in_world(table, transform):
    transform = np.asarray(transform)
    point = transform[:3, :3] @ np.asarray(table['plane_capture']['point_m']) + transform[:3, 3]
    normal = transform[:3, :3] @ np.asarray(table['plane_capture']['normal'])
    return point, normal / np.linalg.norm(normal)


def apply_reference_table(directory, table=None):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    table = table or manifest.get('table_alignment') or capture_table(manifest['raw_directory'])
    with np.load(directory / 'reference.npz') as archive:
        transform = archive['world_from_capture'] if 'world_from_capture' in archive else np.asarray(manifest['world_from_capture'])
    point, normal = plane_in_world(table, transform)
    np.testing.assert_allclose(normal, [0., 0., 1.], atol=1e-8)
    scene = directory / 'scene.xml'
    tree = ET.parse(scene); floor = tree.getroot().find('.//geom[@name="floor"]')
    previous = list(map(float, floor.get('pos', '0 0 0').split()))

    position = [*previous[:2], float(point[2])]
    floor.set('pos', ' '.join(format(v, '.17g') for v in position))
    if not np.allclose(previous, position, rtol=0, atol=1e-12):
        temporary = directory / 'scene.table.tmp'
        tree.write(temporary, encoding='unicode'); temporary.replace(scene)
    value = dict(table, world_from_capture=np.asarray(transform).tolist(),
                 scene_floor_position_m=position, scene_floor_normal=normal.tolist())
    write_table(directory, value)
    manifest['table_alignment'] = value

    temporary = directory / 'manifest.table.tmp'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'); temporary.replace(manifest_path)
    return dict(previous_floor_position_m=previous, floor_position_m=position)


def table_corrected_reference(directory, table=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    table = table or manifest.get('table_alignment') or capture_table(manifest['raw_directory'])
    with np.load(directory / 'reference.npz') as archive:
        transform = archive['world_from_capture'] if 'world_from_capture' in archive else np.asarray(manifest['world_from_capture'])
    point, _ = plane_in_world(table, transform)
    floor = ET.parse(directory / 'scene.xml').getroot().find('.//geom[@name="floor"]')
    if manifest.get('table_alignment', {}).get('schema') == SCHEMA and abs(float(floor.get('pos').split()[2]) - point[2]) < 1e-12:
        return directory
    key = hashlib.sha256(json.dumps(table['plane_capture'], sort_keys=True).encode()).hexdigest()[:12]
    corrected = directory.with_name(directory.name + '__table_' + key)
    if not corrected.exists():
        corrected.mkdir()
        for source in directory.iterdir():
            (corrected / source.name).symlink_to(source.resolve(), target_is_directory=source.is_dir())
    apply_reference_table(corrected, table)
    return corrected
