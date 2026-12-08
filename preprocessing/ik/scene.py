import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import trimesh
from contactforge.tasks.robot.joint_limits import apply_position_limits
from contactforge.tasks.robot.hand import HandConfig

ROOT = Path(__file__).resolve().parent


def make_scene(hand, mesh_dir, output, mass, floor_position=(0.0, 0.0, 0.0)):
    template = ROOT / 'assets/templates' / hand
    output.mkdir(parents=True)
    shutil.copytree(template / 'assets', output / 'assets')
    tree = ET.parse(template / 'scene.xml')
    root = tree.getroot()
    apply_position_limits(root, hand)
    hand_config = HandConfig.load(ROOT.parent.parent / 'configs/hands' / (hand + '.json'))
    hand_config.apply_wrist_xml_limits(root)
    root.find('compiler').set('meshdir', 'assets')
    root.find('option').set('timestep', str(1 / float(os.environ.get('IK_PHYSICS_HZ', '1000'))))
    root.find('option').set('gravity', '0 0 -9.81')
    root.find('.//geom[@name="floor"]').set('pos', ' '.join(map(str, floor_position)))
    body = root.find(f'.//body[@name="{hand_config.values["object_body"]}"]')
    old_geoms = {g.get('name') for g in body.findall('geom')}
    old_meshes = {g.get('mesh') for g in body.findall('geom')}
    for g in list(body.findall('geom')) + list(body.findall('inertial')):
        body.remove(g)
    asset = root.find('asset')
    for mesh in list(asset.findall('mesh')):
        if mesh.get('name') in old_meshes:
            asset.remove(mesh)
    contact = root.find('contact')
    prototypes = {}
    for pair in list(contact.findall('pair')):
        a, b = pair.get('geom1'), pair.get('geom2')
        if a in old_geoms or b in old_geoms:
            other = b if a in old_geoms else a
            prototypes.setdefault(
                other, {k: v for k, v in pair.attrib.items() if k not in ('name', 'geom1', 'geom2')}
            )
            contact.remove(pair)
    hulls = sorted((mesh_dir / 'convex').glob('*.obj'))
    for i, path in enumerate(hulls):
        filename = f'capture_pen_{i}.obj'
        shutil.copy2(path, output / 'assets' / filename)
        mesh_name, geom_name = f'capture_pen_{i}', f'right_object_{i}'
        ET.SubElement(asset, 'mesh', name=mesh_name, file=filename)
        ET.SubElement(
            body,
            'geom',
            name=geom_name,
            type='mesh',
            mesh=mesh_name,
            contype='0',
            conaffinity='0',
            group='3',
            rgba='0.9 0.4 0.1 1',
        )
        for other, settings in prototypes.items():
            ET.SubElement(contact, 'pair', geom1=other, geom2=geom_name, **settings)
    shutil.copy2(mesh_dir / 'visual.obj', output / 'assets/capture_pen_visual.obj')
    ET.SubElement(asset, 'mesh', name='capture_pen_visual', file='capture_pen_visual.obj')
    ET.SubElement(
        body,
        'geom',
        name='right_object_visual',
        type='mesh',
        mesh='capture_pen_visual',
        contype='0',
        conaffinity='0',
        density='0',
        group='2',
    )

    mesh = trimesh.load(mesh_dir / 'visual.obj', force='mesh')
    solid = mesh.convex_hull
    solid.density = mass / solid.volume
    inertia = solid.moment_inertia
    ET.SubElement(
        body,
        'inertial',
        mass=str(mass),
        pos=' '.join(map(str, solid.center_mass)),
        fullinertia=' '.join(
            map(str, [*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2]])
        ),
    )
    for key in root.findall('keyframe'):
        root.remove(key)
    ET.indent(root, space='  ')
    tree.write(output / 'scene.xml', encoding='unicode')
    mujoco.MjModel.from_xml_path(str(output / 'scene.xml'))
    return output / 'scene.xml'
