import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from capture import mhr
from capture.prepare import write_json
from contactforge.preprocessing.multi_object import compose
from contactforge.preprocessing.ik_contract import validate_ik_package
from contactforge.tasks.env_cfgs import RewardCfg
from contactforge.tasks.multi_object import make_task
from solvers.mapping import map_pen_relative, prescribed_wrist
from solvers.refine import geometry, optimize


def generate_multiple(raw, hand, canonical, project, settings):
    if canonical.exists() and any(canonical.iterdir()):
        raise FileExistsError(f'Preserve previous/partial IK output: {canonical}')
    canonical.mkdir(parents=True, exist_ok=True)
    pending = canonical / 'multi_object_pending.json'
    write_json(pending, dict(stage='joint_ik'))
    objects = sorted((raw / 'object_pose').glob('*.npz'))
    from contactforge.preprocessing.table_alignment import capture_table, write_table

    table = capture_table(raw)
    shared_z = table['alignment_z_offset_m']
    write_table(canonical, table)
    work = canonical / '_work'
    work.mkdir()
    child_settings = copy.deepcopy(settings)
    child_settings.setdefault('saving', {})['ik_intermediates'] = True
    config = work / 'component_config.json'
    write_json(config, child_settings)
    components = []
    for i, obj in enumerate(objects):
        capture = work / f'capture_{i}'
        capture.mkdir()
        write_table(capture, table)
        (capture / 'hand_reconstruction').symlink_to(
            raw / 'hand_reconstruction', target_is_directory=True
        )
        poses = capture / 'object_pose'
        poses.mkdir()
        for path in (raw / 'object_pose').iterdir():
            if path.name.startswith(obj.stem + '.') or path.name == 'symmetries.json':
                (poses / path.name).symlink_to(path.resolve())
        component = canonical / 'objects' / str(i)
        environment = dict(
            os.environ,
            HAND_MIMIC_CONFIG=str(config),
            HAND_MIMIC_MAIN_CONFIG=str(config),
            IK_SKIP_REFINEMENT='1',
            IK_WORLD_Z_OFFSET=str(shared_z),
        )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name('pipeline.py')),
                str(capture),
                hand,
                str(component),
                str(project),
            ],
            env=environment,
            check=True,
        )
        components.append(component)
    names = [p.stem for p in objects]
    model = compose(canonical, names, components)
    reward = json.loads(os.environ['IK_REWARD_CONFIG'])
    options = json.loads(os.environ['IK_REFINEMENT_CONFIG'])
    device = os.environ.get('IK_REFINE_DEVICE', os.environ.get('IK_DEVICE', 'cpu'))
    mdp = make_task(canonical, device, RewardCfg(**reward), goal_stride=1)
    chains, bodies, offsets = geometry(model, mdp.hand.values)
    mappings = []
    for component in components:
        adapter = json.loads((component / '_work/ik/adapter.json').read_text())
        targets = dict(np.load(component / '_work/ik/robot_targets.npz'))
        calibration = np.asarray(adapter['human_palm_from_robot_palm'])
        human = targets['human_keypoints_local'] @ calibration[:3, :3].T + calibration[:3, 3]
        mappings.append(
            map_pen_relative(
                human,
                targets['palm_pose'] @ np.linalg.inv(calibration),
                targets['object_pose'],
                chains,
                calibration,
            )
        )
    mapped = dict(mappings[0])
    for key in ('target_world', 'root_translation'):
        mapped[key] = np.mean([v[key] for v in mappings], axis=0)
    mapped['root_pose'] = mappings[0]['root_pose'].copy()
    mapped['root_pose'][:, :3, 3] = np.mean([v['root_pose'][:, :3, 3] for v in mappings], axis=0)
    _, wrist = prescribed_wrist(model, adapter, mapped['root_pose'])
    progress = []

    def report(stage, values):
        row = dict(stage=stage, loss=float(values[0].detach()), num_objects=len(objects))
        progress.append(row)
        write_json(work / 'joint_refinement.json', progress)
        print(json.dumps(row), flush=True)

    best = optimize(
        mdp, wrist, mapped, bodies, offsets, int(os.environ['IK_REFINE_STEPS']), report, options
    )
    n = mdp.num_joints
    for component in components:
        ref = dict(np.load(component / 'reference.npz'))
        ref['qpos'][:, :6], ref['qpos'][:, 6:n] = wrist, best
        ref['qvel'][:-1, :n] = np.diff(ref['qpos'][:, :n], axis=0) * mdp.frequency
        ref['qvel'][-1, :n] = ref['qvel'][-2, :n]
        ref['robot_palm_pose'], ref['root_translation'] = (
            mapped['root_pose'],
            mapped['root_translation'],
        )
        np.savez_compressed(component / 'reference.npz', **ref)
        contract = json.loads((component / 'ik_contract.json').read_text())
        contract.update(
            method='pen_relative_fixed_tip',
            reference_sha256=hashlib.sha256((component / 'reference.npz').read_bytes()).hexdigest(),
            velocity_convention='forward_hand_preserve_object',
        )
        write_json(component / 'ik_contract.json', contract)
    compose(canonical, names, components)

    from contactforge.tasks.robot.hand import position_control_map

    control = json.loads((canonical / 'control.json').read_text())
    control['default_q'] = (position_control_map(model) @ np.r_[wrist[0], best[0]]).tolist()
    for path in [canonical, *components]:
        write_json(path / 'control.json', control)
    for path in components:
        validate_ik_package(path, hand)
    pending.unlink()
    from validation import validate

    write_json(canonical / 'validation.json', validate(canonical, hand))
    manifest = json.loads((canonical / 'manifest.json').read_text())
    manifest.update(
        raw_directory=str(raw),
        object_names=names,
        num_objects=len(names),
        world_from_capture=mhr.world_alignment(shared_z).tolist(),
        ik_method='joint_multi_object_fixed_tip',
        joint_refinement=progress[-1],
    )
    write_json(canonical / 'manifest.json', manifest)
    if not settings.get('saving', {}).get('ik_intermediates', True):
        for path in [canonical, *components]:
            shutil.rmtree(path / '_work', ignore_errors=True)
    print(
        json.dumps(dict(canonical_data=str(canonical), num_objects=len(names), validated=True)),
        flush=True,
    )
