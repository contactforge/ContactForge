import json
import math
from pathlib import Path


def object_mass(raw, override=None):
    if override is not None:
        value = float(override)
    else:
        objects = sorted((Path(raw) / 'object_pose').glob('*.npz'))
        if len(objects) != 1:
            raise ValueError('Expected one object pose archive')
        sidecar = objects[0].with_suffix('.physics.json')
        if sidecar.is_file():
            value = float(json.loads(sidecar.read_text())['mass_kg'])
        elif objects[0].stem in ('red_pen', 'blue_pen', 'legacy_pen'):
            value = 0.041
        else:
            raise ValueError(f'Supply {sidecar.name} or ik.object_mass_kg')
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Object mass must be positive, in kilograms')
    return value
