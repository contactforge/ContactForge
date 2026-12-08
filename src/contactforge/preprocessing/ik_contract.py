import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

METHOD = 'prescribed_palm_local_bone_lengths'


def _training_only_rewards(configuration):
    reward = configuration['parameters']['IK_REWARD_CONFIG']
    for name in ('pen_pos_kernel', 'pen_pos_std', 'policy_contact', 'relative_reference', 'relative_pose',
                 'policy_spherical_invariant', 'wm_spherical_invariant'):
        reward.pop(name, None)
    return configuration


def ik_configuration(hand, object_name, environment):
    from contactforge.tasks.robot.hand import HandConfig
    from contactforge.utils.paths import ROOT

    hand_path = ROOT / 'configs/hands' / (hand + '.json')
    config = HandConfig.load(hand_path)
    paths = [hand_path, ROOT / 'preprocessing/configs/ik/human/mhr.json',
             ROOT / 'preprocessing/ik/assets/templates' / hand / 'scene.xml']
    object_path = ROOT / 'preprocessing/configs/objects' / object_name
    paths.extend(sorted(object_path.rglob('*.json')))
    resources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    keys = ('IK_METHOD', 'IK_ITERATIONS', 'IK_REFINE_STEPS', 'IK_REFERENCE_HZ',
            'IK_PHYSICS_HZ', 'IK_START_FRAME', 'IK_MAX_FRAMES', 'IK_OBJECT_MASS',
            'IK_REWARD_CONFIG', 'IK_REFINEMENT_CONFIG', 'IK_SEED_CONFIG')
    parameters = {key: json.loads(environment[key]) if key.endswith('_CONFIG') else environment[key]
                  for key in keys}

    parameters['IK_REWARD_CONFIG'].pop('contact_cutoff_m', None)
    return _training_only_rewards(dict(resources=resources, parameters=parameters))


def validate_ik_configuration(directory, hand, environment):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'ik_settings.json'
    saved = json.loads(path.read_text()).get('configuration') if path.is_file() else None
    if saved is not None:
        saved = _training_only_rewards(saved)
    current = ik_configuration(hand, manifest['object_name'], environment)
    if saved != current:
        raise ValueError('IK configuration changed or has no configuration record; regenerate IK in a new output directory')


def validate_ik_package(directory, hand=None):
    directory = Path(directory)
    if (directory / 'multi_object_pending.json').exists():
        raise ValueError(f'Joint multi-object IK is incomplete: {directory}')
    if (directory / "objects.json").is_file():
        for obj in json.loads((directory / "objects.json").read_text())["objects"]:
            validate_ik_package(directory / obj["path"], hand)
    marker = directory / 'ik_contract.json'
    if not marker.is_file():
        raise ValueError(
            f'{directory} has no verified IK contract. '
            'Generate all hands with run.py ik --raw-dir RAW --hand HAND --output NEW_DIR; '
            'old imported IK must not be reused as a newly aligned reference.'
        )
    contract = json.loads(marker.read_text())
    if contract.get('version') != 1 or contract.get('method') not in (METHOD, 'pen_relative_fixed_tip'):
        raise ValueError('Unsupported IK pipeline contract')
    if hand is not None and contract['hand'] != hand:
        raise ValueError('IK contract hand differs from selected hand')
    reference = directory / 'reference.npz'
    if hashlib.sha256(reference.read_bytes()).hexdigest() != contract['reference_sha256']:
        raise ValueError('IK reference changed after validation; regenerate its contract')
    if contract.get('ik_solved_before_upsampling') is True:
        hz = contract.get('ik_reference_hz')
        if hz not in (30, 60, 120, 200):
            raise ValueError('Unsupported sparse-human IK reference frequency')
        low = (directory / contract['sparse_reference']).resolve()
        if not low.is_relative_to(directory.resolve()):
            raise ValueError('Sparse IK reference must be part of this package')
        if hashlib.sha256(low.read_bytes()).hexdigest() != contract['source_reference_sha256']:
            raise ValueError('Sparse IK changed after interpolation')
        with np.load(low) as sparse:
            if float(sparse['frequency']) != hz:
                raise ValueError('Sparse IK frequency differs from its contract')
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest.get('ik_reference_hz') != hz or manifest.get('ik_solved_before_upsampling') is not True:
            raise ValueError('IK manifest and sparse reference contract disagree')
    fixed, optimized = contract['prescribed_joints'], contract['optimization_joints']
    if len(set(fixed)) != 6 or not optimized or set(fixed) & set(optimized):
        raise ValueError('IK must optimize finger joints only and prescribe six root joints')
    model = mujoco.MjModel.from_xml_path(str(directory / 'scene.xml'))
    data = mujoco.MjData(model)
    site = model.site(contract['palm_site']).id
    with np.load(reference, allow_pickle=False) as archive:
        qpos = archive['qpos']
        human, robot = archive['human_palm_pose'], archive['robot_palm_pose']
        translation = archive['root_translation'] if contract['method'] == 'pen_relative_fixed_tip' else None
    if not len(qpos) or qpos.shape[1] != model.nq or not np.isfinite(qpos).all():
        raise ValueError('Invalid IK positions')
    calibration = np.asarray(contract['human_palm_from_robot_palm'])
    if human.shape != (len(qpos), 4, 4) or robot.shape != human.shape:
        raise ValueError('Missing per-frame human/robot palm poses')
    if not np.isfinite(human).all() or not np.isfinite(robot).all():
        raise ValueError('Non-finite palm targets')
    expected = human @ calibration
    if translation is not None:
        if translation.shape != (len(qpos), 3) or not np.isfinite(translation).all():
            raise ValueError('Invalid pen-relative root translation')
        expected[:, :3, 3] += translation
    np.testing.assert_allclose(robot, expected, rtol=0, atol=1e-7)
    max_position, max_angle = 0., 0.
    for q, target in zip(qpos, robot):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        max_position = max(max_position, float(np.linalg.norm(data.site_xpos[site]-target[:3, 3])))
        rotation = data.site_xmat[site].reshape(3, 3)
        max_angle = max(max_angle, float(Rotation.from_matrix(target[:3, :3].T @ rotation).magnitude()))
    if max_position > 1e-6 or max_angle > 1e-6:
        raise ValueError(f'IK palm is not prescribed: {max_position:g} m, {max_angle:g} rad')
    return {'method': contract['method'], 'frames': len(qpos), 'palm_position_max_m': max_position,
            'palm_angle_max_rad': max_angle, 'reference_sha256': contract['reference_sha256']}
