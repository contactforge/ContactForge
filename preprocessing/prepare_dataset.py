import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from contactforge.data.dataset import write_manifest


def select_records(task, split, subjects=None, sequences=None):
    definition = json.loads((ROOT / 'datasets/splits' / f'{task}.json').read_text())
    records = [
        r
        for r in definition['records']
        if split == 'candidates'
        or (split == 'all' and r['split'] in ('train', 'test'))
        or r['split'] == split
    ]
    if subjects:
        records = [r for r in records if r['subject'] in subjects]
    if sequences:
        records = [r for r in records if r['name'] in sequences]
    if not records:
        raise ValueError('Selection contains no reviewed sequences')
    return records


def attach_contacts(destination, record, raw, mapping, contacts_root, device, batch_frames):
    import numpy as np
    from contactforge.preprocessing.native_contacts import sampled_contacts

    with np.load(destination / 'reference.npz') as reference:
        frames = reference['frame_indices']
        original_frames = reference['source_frame_indices']
    with np.load(mapping) as points:
        point_ids = points['point_ids']
    if contacts_root is not None:
        source = contacts_root / record['contact_directory']
        available = np.load(source / 'frame_indices.npy')
        rows = np.searchsorted(available, original_frames)
        np.testing.assert_array_equal(available[rows], original_frames)
        contact = np.load(source / 'contact.npy', mmap_mode='r')[rows][:, point_ids]
    else:
        obj = next(
            f['source']
            for f in record['annotation']['files']
            if f['source'].startswith('object_pose/') and f['source'].endswith('.npz')
        )
        contact = sampled_contacts(
            raw, obj, original_frames, ROOT / 'preprocessing/ik/assets/mhr', device, batch_frames
        )[:, point_ids]
    np.savez_compressed(
        destination / 'mhr_contact_labels2377.npz',
        point_ids=point_ids,
        frame_indices=frames,
        source_frame_indices=original_frames,
        contact=contact,
    )
    return dict(
        source_frame_start=int(original_frames[0]),
        source_frame_end=int(original_frames[-1]),
        frames=len(frames),
    )


def main():
    parser = argparse.ArgumentParser(
        description='Prepare reviewed ContactForge selections with the existing IK and resampler.'
    )
    parser.add_argument('--task', choices=['pick_and_place'], required=True)
    parser.add_argument('--split', choices=['train', 'test', 'all', 'candidates'], default='train')
    parser.add_argument(
        '--subject', action='append', help='Anonymous subject_XXX ID; repeat to select several'
    )
    parser.add_argument(
        '--sequence', action='append', help='Exact name from the reviewed split metadata'
    )
    parser.add_argument(
        '--hand', choices=['sharpa_w01', 'wuji_hand2_2', 'shadow'], default='sharpa_w01'
    )
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'data/raw/DexHOI')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/prepared')
    parser.add_argument(
        '--manifest', type=Path, help='Also write this training index (one split only)'
    )
    parser.add_argument(
        '--point-map', type=Path, help='Required for hands without a bundled point map'
    )
    parser.add_argument('--config', type=Path, default=ROOT / 'preprocessing/configs/default.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=128)
    parser.add_argument(
        '--list',
        action='store_true',
        help='Show the reviewed selection without reading raw data or running IK',
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Check input files/frame counts without generating data',
    )
    parser.add_argument(
        '--available-only',
        action='store_true',
        help='Prepare only published captures; manifests are marked available',
    )
    args = parser.parse_args()
    if args.manifest and args.split in ('all', 'candidates'):
        parser.error('--manifest requires train or test, so the two splits are never mixed')
    records = select_records(args.task, args.split, args.subject, sequences=args.sequence)
    if args.list:
        print(
            json.dumps(
                dict(
                    count=len(records),
                    records=[
                        {k: r[k] for k in ['name', 'subject', 'split', 'capture_sequence']}
                        for r in records
                    ],
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    mapping = (
        args.point_map
        or ROOT
        / 'assets/contact'
        / {
            'sharpa_w01': 'sharpa_mhr2377_points.npz',
            'wuji_hand2_2': 'wuji_mhr2377_points.npz',
            'shadow': 'shadow_mhr2377_points.npz',
        }[args.hand]
    )
    if not mapping.is_file():
        raise FileNotFoundError(
            f'Provide this hand\'s MHR point mapping with --point-map: {mapping}'
        )
    from contactforge.preprocessing.hf_dataset import validate_capture

    absent = [r for r in records if validate_capture(args.raw_root, r)]
    if absent and args.manifest:
        raise ValueError(
            'Cannot overwrite a full manifest with missing recordings; omit --manifest for an available subset'
        )
    if absent and not args.available_only:
        raise FileNotFoundError(
            f"Missing {len(absent)} reviewed captures: {[r['name'] for r in absent]}; the fixed split is unchanged"
        )
    records = [r for r in records if r not in absent]
    if not records:
        raise ValueError('No downloaded recordings in this selection')
    if args.check:
        print(json.dumps(dict(input_check='passed', sequences=len(records), hand=args.hand)))
        return
    from contactforge.preprocessing.captures import materialize_segment
    from contactforge.preprocessing.retarget import generate
    from contactforge.preprocessing.prepared_reference import prepare
    from contactforge.preprocessing.reviewed_clips import crop_reference
    from contactforge.preprocessing.config import load_settings

    _, settings = load_settings(args.config)
    settings = deepcopy(settings)
    settings['hand'] = args.hand
    settings['rate']['hz'] = 400
    settings['runtime'].update(device=args.device, ik_device=args.device)
    settings['reward']['collision_mesh_profile'] = (
        None if args.hand != 'sharpa_w01' else settings['reward'].get('collision_mesh_profile')
    )
    target = args.output.resolve() / args.hand / args.task
    motions = []
    for record in records:
        raw = (args.raw_root / record['capture_sequence']).resolve()
        cache = target / '.cache' / record['split'] / record['name']
        cache.mkdir(parents=True, exist_ok=True)
        base_annotation = record.get('retarget_annotation', record['annotation'])
        annotation = dict(
            base_annotation, source_directory=str(raw), sequence=record['capture_sequence']
        )

        annotation['files'] = [
            item
            for item in annotation['files']
            if item['source'] not in ('table_alignment.json', 'frame_range.json')
        ]
        annotation_path = cache / 'segment.json'
        annotation_path.write_text(json.dumps(annotation, indent=2) + '\n')
        cropped = materialize_segment(annotation_path, cache / 'raw')
        canonical = cache / 'canonical'
        settings['paths']['contacts_root'] = str(cache / 'contacts')
        generate(cropped, args.hand, canonical, ROOT / 'preprocessing/ik', settings)
        full_reference = cache / 'reference60'
        if not (full_reference / 'reference.npz').is_file():
            prepare(
                canonical,
                full_reference,
                dict(source_hz=400, control_hz=60, record_hz=60, physics_hz=1000),
                ROOT / 'configs/hands' / f'{args.hand}.json',
            )
        destination = target / record['split'] / record['name']
        if not (destination / 'reference.npz').is_file():
            crop_reference(
                full_reference, destination, base_annotation['start_frame'], record['annotation']
            )
        audit = attach_contacts(
            destination, record, raw, mapping, None, args.device, args.batch_frames
        )
        audit.update(selection=record, canonical=str(canonical), reference_hz=60)
        (destination / 'selection.json').write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + '\n'
        )
        motions.append(
            dict(
                name=record['name'],
                path=str(destination),
                canonical=str(canonical),
                split=record['split'],
            )
        )
        print('PREPARED', record['name'], record['split'], audit['frames'], flush=True)
    for split in ['train', 'test', 'unused']:
        selected = [m for m in motions if m['split'] == split]
        if selected:
            write_manifest(
                selected, target / split / ('motions_available.json' if absent else 'motions.json')
            )
    if args.manifest:
        if absent:
            raise ValueError(
                'Incomplete subset: use generated motions_available.json; full manifest was not overwritten'
            )
        write_manifest(motions, args.manifest)
    print(json.dumps(dict(prepared=len(motions), output=str(target)), indent=2))


if __name__ == '__main__':
    main()
