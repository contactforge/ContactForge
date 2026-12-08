from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from contactforge.tasks.env_cfgs import RewardCfg
from contactforge.tasks.robot.hand import HandConfig
from contactforge.utils.paths import ROOT, project_path

MAIN_CONFIG = Path(os.environ.get('HAND_MIMIC_MAIN_CONFIG', ROOT / 'preprocessing/configs/default.json'))
from contactforge.runners.config import LearningConfig, RunConfig, PEN_SUCCESS_DEFAULTS


RUNTIME_FIELDS = (
    "wm_microbatch", "pi_microbatch", "critic_microbatch", "replay_device", "replay_active_group_only", "replay_pin_memory", "pool_physics", "collection_lanes", "bound_ccd_workspace", "batch_policy_references",
    "replay_distance_dtype", "shared_replay_pool_steps", "shared_replay_page_steps", "shared_replay_replace_fraction",
    "shared_replay_min_pages", "policy_reference_fraction", "policy_latest_fraction",
    "release_cuda_cache_before_collect", "amp", "compile", "reuse_frozen_wm_weights",
    "collision_batch_size", "compile_policy", "policy_group_size", "checkpoint_policy_activations",
)


CONTACT_FIELDS = ("contact_cutoff_m", "signed_contact", "contact_sdf_resolution", "wm_vertex_contact",
                  "contact_point_map", "contact_point_count", "wm_distance_scale_m",
                  "mhr_contact_labels_file",
                  "contact_all_regions", "contact_region_samples", "unexpected_contact_distance",
                  "w_unexpected_contact", "contact_penetration_scale", "w_contact_penetration",
                  "contact_penalty_cap_fraction")


MODEL_FIELDS = (
    "wm_object_conditioning", "wm_object_descriptor", "policy_kind", "joint_dim", "joint_heads", "joint_hidden",
    "policy_contact", "relative_reference", "relative_pose", "policy_spherical_invariant",
    "goal_frames", "hist", "hist_stride", "goal_stride",
    "wm_hidden", "critic_hidden", "test_hidden_dims",
)


CONSTRAINT_FIELDS = (
    "physical_constraints", "ignore_wrist_table_penetration", "collision_mesh_profile",
    "joint_limit_fraction", "w_joint_limit", "w_hard_joint_limit", "w_penetration",
    "penetration_tolerance", "penetration_scale", "hand_motion_limits",
    "hand_velocity_scale", "hand_acceleration_time", "hand_acceleration_limit",
    "w_hand_velocity", "w_hand_acceleration", "hand_torque_scale",
    "hard_velocity_limits", "hard_joint_limits",
)


EPISODE_FIELDS = (
    "reset_sampling_weights", "reset_difficulty_temperature", "reset_history_decay",
    "terminate_pen_only", "term_pen_pos", "term_pen_axis", "term_wrist_pos",
    "term_wrist_ori", "soft_termination_width", "position_error_curriculum",
)


SCHEDULE_FIELDS = ("iterations", "iterations_per_second", "minimum_iterations", "baseline_seconds", "duration_source")


SAVING_FIELDS = ("ckpt_every", "log_every", "log_backend")




def canonicalize(values):
    result = deepcopy(values)
    ik = result.get('ik') or {}
    if 'pen_mass' in ik:
        if 'object_mass_kg' in ik:
            raise ValueError('Set only ik.object_mass_kg')
        ik['object_mass_kg'] = ik.pop('pen_mass')

    for section in ("rate", "runtime", "learning", "model", "reward", "constraints",
                    "episode", "schedule", "iteration_schedule", "ik", "saving", "paths", "contact",
                    "queue", "cluster", "success", "evaluation", "training"):
        if section in result and result[section] is None:
            result.pop(section)
    for section in ('reward', 'constraints'):
        options = result.get(section, {})
        if options.get('collision_mode') == 'hand':
            options.pop('collision_mode')
        if options.get('hand_limits_file') is None:
            options.pop('hand_limits_file', None)
    for section, children in (("saving", ("training", "evaluation", "recording")),
                              ("ik", ("seed", "refinement"))):
        parent = result.get(section, {})
        for child in children:
            if child in parent and parent[child] is None:
                parent.pop(child)

    def move(source, destination, keys):
        old = result.get(source, {})
        for key in keys:
            if key not in old:
                continue
            value = old.pop(key)
            target = result.setdefault(destination, {})
            if key in target and target[key] != value:
                raise ValueError(f"Conflicting {source}.{key} and {destination}.{key}")
            target[key] = value

    move("reward", "contact", CONTACT_FIELDS)
    move("learning", "runtime", RUNTIME_FIELDS)
    move("reward", "runtime", ("collision_batch_size",))
    move("learning", "model", MODEL_FIELDS)
    move("reward", "model", ("wm_object_conditioning", "wm_object_descriptor", "policy_contact", "relative_reference", "relative_pose",
                              "policy_spherical_invariant"))
    move("episode", "model", ("goal_stride",))
    move("reward", "constraints", CONSTRAINT_FIELDS)
    move("learning", "episode", EPISODE_FIELDS)
    move("reward", "episode", EPISODE_FIELDS)
    move("learning", "schedule", SCHEDULE_FIELDS)
    move("iteration_schedule", "schedule", SCHEDULE_FIELDS)
    if result.pop("iteration_schedule", {}):
        raise ValueError("Unknown iteration_schedule fields")
    move("learning", "saving", SAVING_FIELDS)
    ik = result.get('ik', {})
    for old, new in (('device', 'ik_device'), ('refine_device', 'ik_refine_device')):
        if old in ik:
            value = ik.pop(old)
            target = result.setdefault('runtime', {})
            if new in target and target[new] != value:
                raise ValueError(f'Conflicting ik.{old} and runtime.{new}')
            target[new] = value

    rate = result.get("rate", {})
    if "control_hz" in rate:
        control = rate.pop("control_hz")
        if "hz" in rate and rate["hz"] != control:
            raise ValueError("Conflicting rate.hz and rate.control_hz")
        rate["hz"] = control
        if rate.get("source_hz") == rate.get("record_hz") == control:
            rate.pop("source_hz")
            rate.pop("record_hz")

    return result


def resolved_rates(settings):
    rate = settings["rate"]
    return dict(
        source_hz=rate.get("source_hz", rate["hz"]),
        control_hz=rate["hz"],
        record_hz=rate.get("record_hz", rate["hz"]),
        physics_hz=rate["physics_hz"],
    )


def learner_options(settings):
    values = {}
    for section in ("learning", "model", "reward", "constraints", "episode", "contact"):
        for key, value in settings[section].items():
            if key in values:
                raise ValueError(f"Duplicate learner option {section}.{key}")
            values[key] = value
    for key in RUNTIME_FIELDS:
        values[key] = settings["runtime"][key]
    values["iterations"] = settings["schedule"]["iterations"]
    for key in SAVING_FIELDS:
        values[key] = settings["saving"][key]
    return values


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


def default_settings():
    from dataclasses import asdict
    from contactforge.tasks.evaluation_state import DEFAULTS as EVALUATION_DEFAULTS
    learner = asdict(LearningConfig())
    learner.update(iterations_per_second=None, collision_batch_size=0)
    reward = asdict(RunConfig().reward_config())
    reward['reward_profile'] = reward.pop('profile')
    for key in ('terminate_pen_only', 'collision_batch_size', 'collision_mode'):
        reward.pop(key)
    settings = dict(
        hand='wuji_hand2_2',
        experiment=None, experiments={},
        training=dict(mode='joint', sequence=None, sequences=None, wm_checkpoint=None),
        success=deepcopy(PEN_SUCCESS_DEFAULTS),
        evaluation=deepcopy(EVALUATION_DEFAULTS),
        rate=dict(source_hz=120, control_hz=120, record_hz=120, physics_hz=1000),
        runtime=dict(num_envs=768, device='cuda:0', backend='warp', nconmax=512,
                     njmax=2048, nccdmax=None, wm_microbatch=0, pi_microbatch=0,
                     critic_microbatch=0, ik_device='cpu'),
        learning={k:v for k,v in learner.items() if k not in ('wm_microbatch', 'pi_microbatch', 'critic_microbatch')},
        reward=reward,
        episode=dict(goal_stride=1, from_start_fraction=1., start_frame=0,
                     terminate_pen_only=True, max_episode_seconds=10.),
        iteration_schedule=dict(minimum_iterations=15000, baseline_seconds=20, duration_source='reference'),
        ik=dict(method='pen_relative_fixed_tip', iterations=40, refine_steps=600,
                start_frame=0, max_frames=0, object_mass_kg=None),
        paths=dict(dataset_dir=None, data_root='data/raw', contacts_root='data/contact',
                   task_dir='tasks', sequence='sequence.txt', output='results'),
        saving=dict(ik_intermediates=True, prepared_intermediates=False),
    )
    return canonicalize(settings)


def load_settings(path=None, task=None, experiment=None):
    path = project_path(path or MAIN_CONFIG).resolve()
    common = canonicalize(json.loads(MAIN_CONFIG.read_text()))
    supplemental = canonicalize(json.loads(path.read_text())) if path != MAIN_CONFIG.resolve() else {}
    settings = merge(merge(default_settings(), supplemental), common)
    selected = experiment or supplemental.get('experiment') or settings.get('experiment')
    if selected:
        if selected not in settings['experiments']:
            raise ValueError(f'Unknown experiment: {selected}')
        entry = settings['experiments'][selected]
        settings['hand'] = entry['hand']
        settings['paths']['dataset_dir'] = entry['dataset_dir']
        settings['experiment'] = selected
        if 'sequence' in entry:
            settings['training']['sequence'] = entry['sequence']
    frozen_task = supplemental.get('task')
    if frozen_task and frozen_task['hand'] != settings['hand']:
        raise ValueError('Saved task hand differs from config.hand; use a new output directory')
    if task and selected:
        raise ValueError('Use either a joint experiment or a single task')
    if task:
        parts = task.split('/')
        if len(parts) not in (2, 3):
            raise ValueError('Task must be person/sequence')
        person, sequence = parts[:2]
        if len(parts) == 3 and parts[2] != settings['hand']:
            raise ValueError('Task hand differs from config.hand; select the hand in preprocessing/configs/default.json')
        task_path = project_path(settings['paths']['task_dir']) / (person + '.json')
        definition = json.loads(task_path.read_text())
        run = next(r for r in definition['runs'] if r['sequence'] == sequence)
        settings = merge(settings, canonicalize(definition.get('overrides', {})))
        settings = merge(settings, canonicalize(run.get('overrides', {})))
        settings = merge(settings, common)
        settings.update(task=dict(person=person, sequence=sequence, hand=settings['hand'],
                        reference_seconds=run.get('reference_seconds')))

    from dataclasses import asdict
    defaults = asdict(RunConfig())
    for section in ("learning", "runtime", "model", "reward", "constraints", "episode", "contact", "schedule", "saving"):
        for key, value in settings.get(section, {}).items():
            if value is None and defaults.get(key) is not None:
                settings[section][key] = defaults[key]
    if 'PEN_POLICY_CONTACT' in os.environ:
        settings['model']['policy_contact'] = json.loads(os.environ['PEN_POLICY_CONTACT'])
    validate(settings)
    return path, settings


def validate(settings):
    allowed = default_settings()
    allowed["rate"].update(source_hz=None, record_hz=None)
    allowed['runtime'].update(ik_refine_device=None)
    allowed["ik"].update(refinement={}, seed={})
    allowed.update(task={}, data_dir=None,
                   queue=dict.fromkeys(("max_per_gpu", "memory_mb", "reserve_mb", "poll_seconds",
                                        "retries", "evaluation_memory_mb", "early_stop_successes",
                                        "resident_evaluation", "evaluation_workers_per_gpu", "dataset_split", "sequence_manifest")),
                   cluster=dict.fromkeys(("python", "ssh_key", "nodes", "evaluation_gpu")))
    for section, values in settings.items():
        if section not in allowed:
            raise ValueError(f"Unknown config section: {section}")
        if isinstance(values, dict) and section not in ("task", "experiments"):
            unknown = set(values) - set(allowed[section])
            if unknown:
                raise ValueError(f"Unknown {section} config fields: {sorted(unknown)}")
    for name, entry in settings['experiments'].items():
        if (not {'hand', 'dataset_dir'} <= set(entry)
                or set(entry) - {'hand', 'dataset_dir', 'sequence'}
                or entry['hand'] not in ('wuji_hand2_2', 'sharpa_w01', 'shadow')):
            raise ValueError(f'Experiment {name} requires hand, dataset_dir and optional sequence')
        if 'sequence' in entry and (not isinstance(entry['sequence'], str) or not entry['sequence']):
            raise ValueError(f'Experiment {name}: sequence must be a nonempty motion name')
    training = settings['training']
    model, learning = settings['model'], settings['learning']
    if model['policy_kind'] != 'joint':
        raise ValueError('model.policy_kind must be joint')
    if (model['joint_dim'] <= 0 or model['joint_dim'] % 2 or model['joint_heads'] <= 0
            or model['joint_dim'] % model['joint_heads'] or model['joint_hidden'] <= 0):
        raise ValueError('Joint attention needs an even positive dimension divisible by its heads')
    if not 0 <= learning['pi_ema'] < 1:
        raise ValueError('learning.pi_ema must be in [0, 1)')
    if type(learning['wm_full_graph']) is not bool:
        raise ValueError('learning.wm_full_graph must be boolean')
    if training['mode'] not in ('joint', 'per_sequence', 'shared_wm'):
        raise ValueError('training.mode must be joint, per_sequence or shared_wm')
    if training['sequence'] is not None and (not isinstance(training['sequence'], str) or not training['sequence']):
        raise ValueError('training.sequence must be null or a nonempty motion name')
    if training['mode'] != 'per_sequence' and training['sequence'] is not None:
        raise ValueError('Selecting a sequence requires training.mode=per_sequence')
    sequences = training['sequences']
    if sequences is not None:
        if (training['mode'] != 'shared_wm' or not isinstance(sequences, list)
                or not sequences or any(not isinstance(s, str) or not s for s in sequences)
                or len(set(sequences)) != len(sequences)):
            raise ValueError('training.sequences requires shared_wm and distinct nonempty sequence names')
    if training['wm_checkpoint'] is not None and training['mode'] != 'shared_wm':
        raise ValueError('training.wm_checkpoint requires shared_wm')
    ik_options = {
        "refinement": {"tip_std", "intermediate_std", "intermediate_weight", "contact_weight",
                       "collision_weight", "smooth_std", "smooth_weight", "lr_schedule",
                       "projection_interval", "dense_projection_tail", "velocity_margin",
                       "projection_smooth_weight", "projection_tolerance", "projection_max_iterations",
                       "report_every"},
        "seed": {"first_frame_iterations", "collision_weight", "joint_step", "position_std",
                 "direction_std", "contact_std", "smooth_weight"},
    }
    for section, names in ik_options.items():
        unknown = set(settings["ik"].get(section, {})) - names
        if unknown:
            raise ValueError(f"Unknown ik.{section} fields: {sorted(unknown)}")
    if settings['contact']['contact_cutoff_m'] <= 0 or settings['learning']['wm_contact_weight'] < 0:
        raise ValueError('contact_cutoff_m must be positive and wm_contact_weight nonnegative')
    from contactforge.tasks.evaluation_state import validate as validate_evaluation
    validate_evaluation(settings['evaluation'])
    from contactforge.tasks.position_curriculum import validate as validate_position_curriculum
    validate_position_curriculum(settings['episode'].get('position_error_curriculum'))
    success = settings['success']
    if type(success['position_from_termination']) is not bool:
        raise ValueError('success.position_from_termination must be boolean')
    if settings['schedule']['duration_source'] not in ('reference', 'source_video'):
        raise ValueError('schedule.duration_source must be reference or source_video')
    if (not math.isfinite(success['pen_position_m']) or success['pen_position_m'] <= 0
            or not math.isfinite(success['pen_rotation_deg']) or not 0 < success['pen_rotation_deg'] <= 180):
        raise ValueError('success requires pen_position_m > 0 and 0 < pen_rotation_deg <= 180')
    rate = resolved_rates(settings)
    for key in ('source_hz', 'control_hz', 'physics_hz', 'record_hz'):
        if not isinstance(rate[key], (int, float)) or rate[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if rate['physics_hz'] < rate['control_hz']:
        raise ValueError('physics_hz must be at least control_hz')
    if type(settings['learning']['critic_minibatches']) is not int or settings['learning']['critic_minibatches'] < 0:
        raise ValueError('critic_minibatches: use 0 for one full batch, or a positive number of groups')
    runtime = settings['runtime']
    if runtime['num_envs'] < 1:
        raise ValueError('num_envs must be positive')
    for key in ('wm_microbatch', 'pi_microbatch', 'critic_microbatch'):
        if runtime[key] < 0:
            raise ValueError(f'{key}: use 0 for no splitting, or a positive chunk size')


def ik_environment(settings):
    from dataclasses import asdict
    from contactforge.tasks.robot.hand import HandConfig
    ik = settings['ik']
    reward = {key: value for key, value in learner_options(settings).items()
              if key in RunConfig.__dataclass_fields__}
    hand_path = ROOT / 'configs/hands' / (settings['hand'] + '.json')
    reward['collision_mode'] = HandConfig.load(hand_path).values['collision_mode']
    shared = asdict(RunConfig(**reward).reward_config())
    shared.pop("wrist_budget")
    shared.pop('position_error_curriculum')
    return dict(IK_REWARD_CONFIG=json.dumps(shared),
                IK_CONTACT_CUTOFF_M=str(settings["contact"]["contact_cutoff_m"]),
                IK_CONTACTS_ROOT=str(project_path(settings['paths']['contacts_root'])),
                IK_REFINEMENT_CONFIG=json.dumps(ik.get('refinement', {})),
                IK_KEEP_INTERMEDIATES=str(int(settings.get('saving', {}).get('ik_intermediates', True))),
                IK_SEED_CONFIG=json.dumps(ik.get('seed', {})),
                IK_METHOD=ik['method'],
                IK_ITERATIONS=str(ik['iterations']), IK_REFINE_STEPS=str(ik['refine_steps']),
                IK_DEVICE=settings['runtime']['ik_device'],
                IK_REFINE_DEVICE=settings['runtime'].get('ik_refine_device') or settings['runtime']['device'],
                IK_REFERENCE_HZ=str(resolved_rates(settings)['source_hz']),
                IK_PHYSICS_HZ=str(settings['rate']['physics_hz']),
                IK_START_FRAME=str(ik['start_frame']), IK_MAX_FRAMES=str(ik['max_frames']),
                IK_OBJECT_MASS=json.dumps(ik['object_mass_kg']))
