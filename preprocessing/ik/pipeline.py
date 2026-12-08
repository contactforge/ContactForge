import argparse
import json
import os
from pathlib import Path
import shutil
import torch
from capture import mhr
from capture.prepare import HUMAN, MESH, prepare_capture, write_json
from scene import make_scene
from solvers.seed import solve
from validation import validate

ROOT = Path(__file__).resolve().parent
HANDS = ('wuji_hand2_2', 'sharpa_w01', 'shadow')


def main():
    parser = argparse.ArgumentParser(
        description='Configured capture -> native-frequency seed IK -> temporal refinement -> validated package.'
    )
    parser.add_argument('raw_dir', type=Path)
    parser.add_argument('hand', choices=HANDS)
    parser.add_argument('canonical_dir', type=Path)
    parser.add_argument('project_dir', type=Path)
    args = parser.parse_args()
    from contactforge.preprocessing.config import load_settings, ik_environment

    _, settings = load_settings(os.environ.get('HAND_MIMIC_CONFIG'))
    if args.hand != settings['hand']:
        parser.error('Select the hand in preprocessing/configs/default.json')
    os.environ.update(ik_environment(settings))
    method = os.environ['IK_METHOD']
    if method not in ('auto', 'pen_relative_fixed_tip'):
        parser.error('IK_METHOD must be auto or pen_relative_fixed_tip')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    raw, canonical = args.raw_dir.resolve(), args.canonical_dir.resolve()
    if len(list((raw / 'object_pose').glob('*.npz'))) > 1:
        from multiple import generate_multiple

        return generate_multiple(raw, args.hand, canonical, args.project_dir, settings)
    canonical.mkdir(parents=True, exist_ok=True)
    if any(canonical.iterdir()):
        raise FileExistsError(
            'CANONICAL_DIR must be empty; preserve partial/previous outputs separately'
        )
    device = os.environ.get('IK_DEVICE', 'cpu')
    if torch.device(device).type == 'cuda':
        torch.empty(1, device=device)
    from contactforge.preprocessing.object_properties import object_mass

    mass = object_mass(raw, json.loads(os.environ['IK_OBJECT_MASS']))
    work = canonical / '_work'
    work.mkdir()
    metadata = prepare_capture(raw, work, device, contacts_root=os.environ.get('IK_CONTACTS_ROOT'))
    raw_audit = metadata['raw_audit']
    scale, z_offset, start = metadata['mesh_scale'], metadata['z_offset'], metadata['start']
    human, motion_dir, mesh_dir = work / HUMAN, work / 'motion', work / MESH
    labels = human / 'semantic_contacts_20.npz'
    motion = motion_dir / 'hand_motion.npz'
    capture = human / 'trajectory_keypoints.npz'
    reference_hz = int(os.environ.get('IK_REFERENCE_HZ', '400'))
    sampling_audit = None
    if reference_hz != 400:
        from capture.frequency import sample_human_reference

        sampled, sampling_audit = sample_human_reference(work, reference_hz)
        motion = sampled / 'hand_motion.npz'
        capture = sampled / 'trajectory_keypoints.npz'
        labels = sampled / 'semantic_contacts_20.npz'
    from contactforge.preprocessing.table_alignment import plane_in_world

    floor_position, _ = plane_in_world(metadata['table_alignment'], mhr.world_alignment(z_offset))
    scene = make_scene(args.hand, mesh_dir, work / 'scene', mass, floor_position)
    from contactforge.tasks.robot.hand import HandConfig

    hand_config = HandConfig.load(ROOT.parent.parent / f'configs/hands/{args.hand}.json')
    values = dict(hand_config.values)
    adapter_path = work / 'adapter.json'
    write_json(adapter_path, hand_config.ik_adapter())
    shared_reward = json.loads(os.environ.get('IK_REWARD_CONFIG', '{}'))
    solve(
        motion,
        scene,
        adapter_path,
        work / 'ik',
        iterations=int(os.environ.get('IK_ITERATIONS', '40')),
        ignored_table_geoms=(
            values['wrist_collision_geoms']
            if shared_reward.get('ignore_wrist_table_penetration', True)
            else ()
        ),
        options=dict(
            json.loads(os.environ.get('IK_SEED_CONFIG', '{}')),
            penetration_tolerance=shared_reward.get('penetration_tolerance', 0.0005),
        ),
    )
    from contactforge.preprocessing.importer import import_spider

    values['canonical_data'] = str(canonical)
    values['import'] = dict(
        scene=str(scene),
        trajectory=str(work / 'ik/reference.npz'),
        capture=str(capture),
        contact_labels=str(labels),
        surface_calibration=values['surface_calibration'],
        symmetries=str(work / 'raw/symmetries.json'),
    )
    hand_path = work / 'export_hand.json'
    write_json(hand_path, values)
    exported = work / 'canonical_export'
    import_spider(hand_path, exported, physics_hz=int(os.environ.get('IK_PHYSICS_HZ', '1000')))
    for p in list(exported.iterdir()):
        shutil.move(str(p), canonical / p.name)
    exported.rmdir()
    values['import'] = None
    write_json(canonical / 'hand.json', values)
    summary = json.loads((work / 'ik/summary.json').read_text())
    manifest = json.loads((canonical / 'manifest.json').read_text())
    manifest.update(
        raw_audit,
        table_alignment=metadata['table_alignment'],
        raw_capture_frames=raw_audit['frames'],
        hand=args.hand,
        reference_hz=reference_hz,
        world_from_capture=mhr.world_alignment(z_offset).tolist(),
        mesh_scale=scale,
        object_mass_kg=mass,
        object_inertia_method='uniform convex hull at configured mass',
        full_capture=(start == 0 and summary['frames'] == raw_audit['frames']),
        frames=summary['frames'],
        ik_method='prescribed global palm, robot bone-length mapping, local finger IK',
        ik_summary=summary,
        dynamic_execution_validated=False,
        note='New IK from this raw capture; failed IK frames retained and reported, not silently clipped or dropped.',
    )
    manifest['preprocessing_device'] = metadata['device']
    write_json(canonical / 'manifest.json', manifest)
    from contactforge.preprocessing.table_alignment import apply_reference_table

    apply_reference_table(canonical, metadata['table_alignment'])
    if not os.environ.get('IK_SKIP_REFINEMENT') and (
        method == 'pen_relative_fixed_tip' or args.hand in ('wuji_hand2_2', 'sharpa_w01')
    ):
        from solvers.refine import refine

        refine(
            canonical,
            os.environ.get('IK_REFINE_DEVICE', 'cuda:0' if torch.cuda.is_available() else 'cpu'),
            steps=int(os.environ.get('IK_REFINE_STEPS', '600')),
            reward_config=shared_reward,
            options=json.loads(os.environ.get('IK_REFINEMENT_CONFIG', '{}')),
        )
    if sampling_audit is not None:
        from capture.frequency import finalize_native_reference

        finalize_native_reference(canonical, sampling_audit)
    from contactforge.preprocessing.ik_contract import ik_configuration

    write_json(
        canonical / 'ik_settings.json',
        {
            'configuration': ik_configuration(args.hand, raw_audit['object_name'], os.environ),
            'reward': shared_reward,
            'refinement': json.loads(os.environ.get('IK_REFINEMENT_CONFIG', '{}')),
            'seed': json.loads(os.environ.get('IK_SEED_CONFIG', '{}')),
        },
    )
    check = validate(canonical, args.hand)
    write_json(canonical / 'validation.json', check)
    if os.environ.get('IK_KEEP_INTERMEDIATES', '1') == '0':
        shutil.rmtree(work)
    print(json.dumps(check), flush=True)


if __name__ == '__main__':
    main()
