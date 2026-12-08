import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from contactforge.utils.paths import ROOT
from contactforge.preprocessing.ik_contract import validate_ik_package


def generate(raw_dir, hand, output, ik_root, settings=None):
    ik_root, raw_dir, output = map(lambda p: Path(p).resolve(), (ik_root, raw_dir, output))
    if (output / 'reference.npz').is_file():
        audit = validate_ik_package(output, hand)
        return {
            'canonical_data': str(output),
            'hand_config': str(output / 'hand.json'),
            'prepared_data': str(output.parent / (output.name + '_prepared')),
            'validation': audit,
        }
    entry = ik_root / 'run_ik.sh'
    adapter = ROOT / 'configs/hands' / (hand + '.json')
    if not entry.is_file() or not adapter.is_file():
        raise ValueError(f'No shared IK entry/config for {hand} in {ik_root}')
    if not (raw_dir / 'hand_reconstruction/right_hand.npz').is_file():
        raise FileNotFoundError('Raw capture must contain hand_reconstruction/right_hand.npz')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a new IK output; existing references are preserved')
    env = dict(os.environ, PEN_PYTHON=sys.executable)
    if settings is None:
        from contactforge.preprocessing.config import load_settings

        _, settings = load_settings()
    if hand != settings['hand']:
        raise ValueError('Select the hand in preprocessing/configs/default.json')
    with tempfile.TemporaryDirectory(prefix='hand-mimic-ik-config-') as directory:
        config = Path(directory) / 'config.json'
        config.write_text(json.dumps(settings))
        env['HAND_MIMIC_CONFIG'] = str(config)
        env['HAND_MIMIC_MAIN_CONFIG'] = str(config)
        subprocess.run(
            ['bash', str(entry), str(raw_dir), hand, str(output), str(ROOT)], env=env, check=True
        )
    audit = validate_ik_package(output, hand)
    return {
        'canonical_data': str(output),
        'hand_config': str(output / 'hand.json'),
        'prepared_data': str(output.parent / (output.name + '_prepared')),
        'validation': audit,
    }
