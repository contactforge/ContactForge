from copy import deepcopy
from dataclasses import asdict
import json
import os

from contactforge.tasks.env_cfgs import RewardCfg
from contactforge.tasks.robot.hand import HandConfig
from contactforge.utils.paths import ROOT, project_path

DEFAULT_CONFIG = ROOT / 'preprocessing/configs/default.json'


def merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if value is None and isinstance(result.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolved_rates(settings):
    rate = settings['rate']
    return dict(
        source_hz=rate.get('source_hz', rate['hz']),
        control_hz=rate['hz'],
        record_hz=rate.get('record_hz', rate['hz']),
        physics_hz=rate['physics_hz'],
    )


def load_settings(path=None):
    path = project_path(path or os.environ.get('HAND_MIMIC_MAIN_CONFIG', DEFAULT_CONFIG)).resolve()
    settings = json.loads(DEFAULT_CONFIG.read_text())
    if path != DEFAULT_CONFIG.resolve():
        settings = merge(settings, json.loads(path.read_text()))
    validate(settings)
    return path, settings


def validate(settings):
    unknown = settings.keys() - {'hand', 'rate', 'runtime', 'paths', 'saving', 'ik', 'reward'}
    if unknown:
        raise ValueError(f'Unknown preprocessing sections: {sorted(unknown)}')
    HandConfig.load(ROOT / 'configs/hands' / f"{settings['hand']}.json")
    RewardCfg(**settings['reward'])
    rate = resolved_rates(settings)
    if any(value <= 0 for value in rate.values()) or rate['physics_hz'] < rate['control_hz']:
        raise ValueError('Sampling rates must be positive and physics_hz >= control_hz')
    ik = settings['ik']
    if ik['method'] not in ('auto', 'pen_relative_fixed_tip'):
        raise ValueError('IK method must be auto or pen_relative_fixed_tip')
    for key in ('iterations', 'refine_steps', 'start_frame', 'max_frames'):
        if not isinstance(ik[key], int) or ik[key] < 0:
            raise ValueError(f'ik.{key} must be a nonnegative integer')


def ik_environment(settings):
    ik = settings['ik']
    hand = HandConfig.load(ROOT / 'configs/hands' / f"{settings['hand']}.json")
    reward = asdict(
        RewardCfg(**dict(settings['reward'], collision_mode=hand.values['collision_mode']))
    )
    reward.pop('wrist_budget')
    reward.pop('position_error_curriculum')
    return dict(
        IK_REWARD_CONFIG=json.dumps(reward),
        IK_CONTACT_CUTOFF_M=str(reward['contact_cutoff_m']),
        IK_CONTACTS_ROOT=str(project_path(settings['paths']['contacts_root'])),
        IK_REFINEMENT_CONFIG=json.dumps(ik.get('refinement', {})),
        IK_KEEP_INTERMEDIATES=str(int(settings['saving']['ik_intermediates'])),
        IK_SEED_CONFIG=json.dumps(ik.get('seed', {})),
        IK_METHOD=ik['method'],
        IK_ITERATIONS=str(ik['iterations']),
        IK_REFINE_STEPS=str(ik['refine_steps']),
        IK_DEVICE=settings['runtime']['ik_device'],
        IK_REFINE_DEVICE=settings['runtime'].get('ik_refine_device')
        or settings['runtime']['device'],
        IK_REFERENCE_HZ=str(resolved_rates(settings)['source_hz']),
        IK_PHYSICS_HZ=str(settings['rate']['physics_hz']),
        IK_START_FRAME=str(ik['start_frame']),
        IK_MAX_FRAMES=str(ik['max_frames']),
        IK_OBJECT_MASS=json.dumps(ik['object_mass_kg']),
    )
