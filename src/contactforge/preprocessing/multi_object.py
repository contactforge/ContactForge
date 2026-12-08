import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def compose(directory, names, components):
    directory = Path(directory)
    components = [Path(p) for p in components]
    refs = [dict(np.load(p / 'reference.npz')) for p in components]
    from contactforge.tasks.robot.hand import HandConfig

    hand = HandConfig.from_data(components[0])
    first = mujoco.MjModel.from_xml_path(str(components[0] / 'scene.xml'))
    n, _ = hand.validate(first)
    for ref in refs[1:]:
        np.testing.assert_array_equal(ref['frame_indices'], refs[0]['frame_indices'])
        np.testing.assert_allclose(ref['time'], refs[0]['time'], atol=1e-10)
        if float(ref['frequency']) != float(refs[0]['frequency']):
            raise ValueError('Objects must share the same time grid')
    for ref, path in zip(refs, components):
        ref['qpos'][:, :n], ref['qvel'][:, :n] = refs[0]['qpos'][:, :n], refs[0]['qvel'][:, :n]
        for key in ('human_palm_pose', 'robot_palm_pose', 'root_translation', 'world_from_capture'):
            if key in refs[0]:
                ref[key] = refs[0][key]
        np.savez_compressed(path / 'reference.npz', **ref)
        if (components[0] / 'ik_contract.json').exists():
            contract = json.loads((components[0] / 'ik_contract.json').read_text())
            contract['reference_sha256'] = hashlib.sha256(
                (path / 'reference.npz').read_bytes()
            ).hexdigest()
            (path / 'ik_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
        shutil.copy2(components[0] / 'control.json', path / 'control.json') if path != components[
            0
        ] else None
    ref = dict(refs[0])
    ref['qpos'] = np.concatenate([refs[0]['qpos'][:, :n], *[r['qpos'][:, n:] for r in refs]], -1)
    ref['qvel'] = np.concatenate([refs[0]['qvel'][:, :n], *[r['qvel'][:, n:] for r in refs]], -1)
    np.savez_compressed(directory / 'reference.npz', **ref)
    trees = [ET.parse(p / 'scene.xml').getroot() for p in components]

    for root, path in zip(trees, components):
        compiler = root.find('compiler')
        for asset in root.findall('asset/*'):
            if asset.get('file'):
                base = compiler.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
                target = (path / base / asset.get('file')).resolve()
                try:
                    asset.set('file', str(target.relative_to(directory.resolve())))
                except ValueError:
                    asset.set('file', str(target))
        compiler.set('meshdir', '')
        compiler.set('texturedir', '')
    root = trees[0]
    collisions = [
        [
            g.get('name')
            for g in root.findall(f'.//body[@name="{hand.values["object_body"]}"]/geom')
            if 'visual' not in g.get('name', '')
        ]
    ]
    for index, other in enumerate(trees[1:], 1):
        body = other.find(f'.//body[@name="{hand.values["object_body"]}"]')
        old_names = {g.get('name') for g in body.findall('geom')}
        renamed = {}

        for asset in other.findall('asset/*'):
            if asset.get('name'):
                renamed[asset.get('name')] = f'object{index}_{asset.get("name")}'
        for element in body.iter():
            if element.get('name'):
                renamed[element.get('name')] = element.get('name') + f'__object{index}'
        for element in list(other.findall('asset/*')) + list(body.iter()):
            for key in ('name', 'mesh', 'material', 'texture'):
                if element.get(key) in renamed:
                    element.set(key, renamed[element.get(key)])
        for asset in other.findall('asset/*'):
            root.find('asset').append(asset)
        root.find('worldbody').append(body)
        contact = root.find('contact')
        if contact is None:
            contact = ET.SubElement(root, 'contact')
        for pair in other.findall('contact/pair'):
            if pair.get('geom1') in old_names or pair.get('geom2') in old_names:
                for key in ('geom1', 'geom2'):
                    if pair.get(key) in old_names:
                        pair.set(key, renamed[pair.get(key)])
                if pair.get('name'):
                    pair.set('name', pair.get('name') + f'__object{index}')
                contact.append(pair)
        collisions.append(
            [g.get('name') for g in body.findall('geom') if 'visual' not in g.get('name', '')]
        )

    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for i, geoms in enumerate(collisions):
        for other in collisions[:i]:
            for a in geoms:
                for b in other:
                    ET.SubElement(contact, 'pair', geom1=a, geom2=b)
    for key in root.findall('keyframe'):
        root.remove(key)
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(directory / 'scene.xml', encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(directory / 'scene.xml'))
    hand.validate(model)
    for name in (
        'hand.json',
        'control.json',
        'symmetries.json',
        'semantic_surfaces20.npz',
        'manifest.json',
        'ik_contract.json',
        'ik_settings.json',
        'ik_frequency.json',
    ):
        if (components[0] / name).exists():
            shutil.copy2(components[0] / name, directory / name)
    layout = dict(
        version=1,
        objects=[
            dict(name=name, path=str(p.relative_to(directory)))
            for name, p in zip(names, components)
        ],
    )
    (directory / 'objects.json').write_text(json.dumps(layout, indent=2) + '\n')
    manifest = json.loads((directory / 'manifest.json').read_text())
    manifest.update(num_objects=len(names), object_names=names, shared_hand_reference=True)
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    marker = directory / 'ik_contract.json'
    if marker.exists():
        contract = json.loads(marker.read_text())
        contract['reference_sha256'] = hashlib.sha256(
            (directory / 'reference.npz').read_bytes()
        ).hexdigest()
        marker.write_text(json.dumps(contract, indent=2) + '\n')
    return model


def prepare(source, destination, rate, hand_path, keep_intermediates=False):
    from contactforge.preprocessing.prepared_reference import prepare as prepare_one

    source, destination = Path(source), Path(destination)
    layout = json.loads((source / 'objects.json').read_text())['objects']
    destination.mkdir(parents=True)
    components = []
    for obj in layout:
        path = destination / obj['path']
        prepare_one(source / obj['path'], path, rate, hand_path, keep_intermediates)
        components.append(path)
    compose(destination, [o['name'] for o in layout], components)
    audit = json.loads((components[0] / 'resampling.json').read_text())
    audit.update(
        canonical_reference=str(source.resolve()),
        num_objects=len(layout),
        canonical_sha256=hashlib.sha256((source / 'reference.npz').read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256((destination / 'reference.npz').read_bytes()).hexdigest(),
    )
    (destination / 'resampling.json').write_text(json.dumps(audit, indent=2) + '\n')
    manifest = json.loads((destination / 'manifest.json').read_text())
    manifest.update(audit)
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return audit
