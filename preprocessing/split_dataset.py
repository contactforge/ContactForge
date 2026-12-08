import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from contactforge.preprocessing.hf_dataset import validate_capture, load_capture_segment


def main():
    parser = argparse.ArgumentParser(
        description='Generate anonymous pick segments, then apply the fixed 80/20 selection.'
    )
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'data/raw/DexHOI')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/pick_and_place')
    parser.add_argument(
        '--definition', type=Path, default=ROOT / 'datasets/splits/pick_and_place.json'
    )
    parser.add_argument(
        '--available-only',
        action='store_true',
        help='Validate the published subset; do not call it the complete 80/20 split',
    )
    args = parser.parse_args()
    definition = json.loads(args.definition.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    available, missing = [], []
    for record in definition['records']:
        absent = validate_capture(args.raw_root, record)
        if absent:
            missing.append(dict(name=record['name'], split=record['split'], files=absent))
            continue
        destination = output / 'segments' / record['name'] / 'segment.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        annotation = dict(
            record['annotation'],
            sequence=record['capture_sequence'],
            source_directory=os.path.relpath(
                (args.raw_root / record['capture_sequence']).resolve(), destination.parent
            ),
        )
        destination.write_text(json.dumps(annotation, indent=2) + '\n')
        clip = load_capture_segment(destination)
        assert all(
            len(value) == annotation['frame_count']
            for archive in clip['arrays'].values()
            for value in archive.values()
        )
        available.append(record)
    report = dict(
        repository=definition['repository'],
        revision=definition['revision'],
        candidates_expected=len(definition['records']),
        candidates_generated=len(available),
        expected={'train': 80, 'test': 20},
        available={s: sum(r['split'] == s for r in available) for s in ('train', 'test', 'unused')},
        complete=not missing,
        missing=missing,
    )
    (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    suffix = '_available' if missing else ''
    for split in ('train', 'test', 'unused'):
        selected = [
            dict(name=r['name'], annotation='segments/' + r['name'] + '/segment.json')
            for r in available
            if r['split'] == split
        ]
        (output / (split + suffix + '.json')).write_text(
            json.dumps(dict(complete=not missing, segments=selected), indent=2) + '\n'
        )
    print(json.dumps({k: v for k, v in report.items() if k != 'missing'}, indent=2))
    if missing and not args.available_only:
        raise SystemExit(
            f'Missing {len(missing)} captures. See {output / "validation.json"}; the original 80/20 split has not been replaced.'
        )


if __name__ == '__main__':
    main()
