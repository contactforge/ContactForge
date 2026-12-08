import numpy as np

NAMES = tuple(f'{finger}_{part}' for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')
              for part in ('1', '2', '3', 'null'))
CONTACT_DIM = len(NAMES)
STATE_VERSION = 3
DEFAULT_CUTOFF = 0.005


def contact_strength(distance, cutoff):
    if cutoff <= 0:
        raise ValueError('contact cutoff must be positive')
    value = 1 - distance / cutoff
    return value.clamp(0, 1) if hasattr(value, 'clamp') else np.clip(value, 0, 1).astype(np.float32)


def add_contact_labels(values, cutoff):
    values['contact_strength'] = contact_strength(values['distance'], cutoff)
    values['contact_cutoff_m'] = np.array(cutoff)
    return values
