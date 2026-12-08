import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from contactforge.preprocessing.prepared_reference import linear, rotations
from capture.prepare import HUMAN


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def nearest_indices(times, target):
    right = np.searchsorted(times, target).clip(0, len(times) - 1)
    left = np.maximum(0, right - 1)
    return np.where(abs(target - times[left]) <= abs(target - times[right]), left, right)


def validate_source_frames(frames, audit=None):
    delta = np.diff(frames)
    bad = np.flatnonzero(delta <= 0)
    if not len(bad):
        return
    padded_tail = (
        audit is not None
        and len(bad) == 1
        and bad[0] == len(frames) - 2
        and delta[-1] == 0
        and frames[-1] == audit['original_last_frame']
        and len(frames) == audit['frames']
        and 0 < audit['end_padding_seconds'] < 1 / audit['ik_reference_hz'] + 1e-10
    )
    if not padded_tail:
        raise ValueError(
            'Source frame indices must increase except for an audited padded final frame'
        )


def sample_array(value, times, target):
    if value.dtype.kind in 'biu' or not np.isfinite(value).all():
        return value[nearest_indices(times, target)]
    return linear(value, times, target)


def sample_pose(pose, times, target):
    result = np.tile(np.eye(4), (len(target), 1, 1))
    result[:, :3, 3] = linear(pose[:, :3, 3], times, target)
    result[:, :3, :3] = rotations(Rotation.from_matrix(pose[:, :3, :3]), times, target).as_matrix()
    return result


def sample_object(pose, times, target):
    result = linear(pose, times, target)
    result[:, 3:] = rotations(Rotation.from_quat(pose[:, [4, 5, 6, 3]]), times, target).as_quat()[
        :, [3, 0, 1, 2]
    ]
    for i in range(1, len(result)):
        if np.dot(result[i - 1, 3:], result[i, 3:]) < 0:
            result[i, 3:] *= -1
    return result


def sample_labels(labels, times, target, frames):
    result = {}
    for key, value in labels.items():
        if key == 'frame_indices':
            result[key] = frames
        elif key not in ('names', 'frequency') and value.ndim and len(value) == len(times):
            result[key] = sample_array(value, times, target)
            if key == 'normal':
                result[key] /= np.maximum(
                    np.linalg.norm(result[key], axis=-1, keepdims=True), 1e-12
                )
        else:
            result[key] = value.copy()
    if 'distance' in result:
        from contactforge.tasks.contact.state import DEFAULT_CUTOFF, add_contact_labels

        add_contact_labels(result, float(result.get('contact_cutoff_m', DEFAULT_CUTOFF)))
    return result


def sample_human_reference(work, hz):
    if hz not in (30, 60, 120, 200):
        raise ValueError(
            'IK_REFERENCE_HZ must be 30, 60, 120 or 200 (or 400 for the original pipeline)'
        )
    work = Path(work)
    source = work / 'motion/hand_motion.npz'
    original = read_npz(source)
    if float(original['frequency']) != 400:
        raise ValueError('Human reference must originate at 400Hz')
    times = original['time']
    np.testing.assert_allclose(np.diff(times), 1 / 400, atol=1e-10)
    target = times[0] + np.arange(int(np.ceil((times[-1] - times[0]) * hz - 1e-9)) + 1) / hz
    if len(target) < 3:
        raise ValueError('At least three sampled human frames are required for temporal IK')
    nearest = nearest_indices(times, target)
    frames = original['frame_indices'][nearest]
    sampled = {k: v.copy() for k, v in original.items()}
    for key in ('keypoints_local', 'contact', 'contact_world', 'contact_distance'):
        sampled[key] = sample_array(original[key], times, target)
    sampled.update(
        palm_pose=sample_pose(original['palm_pose'], times, target),
        object_pose=sample_object(original['object_pose'], times, target),
        time=target,
        frequency=np.array(float(hz)),
        frame_indices=frames,
    )
    output = work / f'reference_{hz}hz'
    output.mkdir()
    np.savez_compressed(output / 'hand_motion.npz', **sampled)

    np.savez_compressed(
        output / 'trajectory_keypoints.npz',
        qpos_obj_right=sampled['object_pose'],
        frame_indices=frames,
        time=target,
        frequency=float(hz),
    )
    labels_path = work / HUMAN / 'semantic_contacts_20.npz'
    np.savez_compressed(
        output / 'semantic_contacts_20.npz',
        **sample_labels(read_npz(labels_path), times, target, frames),
    )
    audit = dict(
        input_hz=400,
        ik_reference_hz=hz,
        frames=len(target),
        original_frames=len(times),
        original_first_frame=int(original['frame_indices'][0]),
        original_last_frame=int(original['frame_indices'][-1]),
        original_duration_seconds=float(times[-1] - times[0]),
        sample_times_seconds=target.tolist(),
        end_padding_seconds=float(max(0, target[-1] - times[-1])),
        order='human_400hz -> sampled_human -> fresh_IK -> same_frequency_training',
        human_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sampled_motion_sha256=hashlib.sha256((output / 'hand_motion.npz').read_bytes()).hexdigest(),
        labels_source_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest(),
    )
    write_json(output / 'sampling.json', audit)
    return output, audit


def finalize_native_reference(canonical, audit):
    from contactforge.preprocessing.ik_contract import validate_ik_package

    canonical = Path(canonical)
    reference = read_npz(canonical / 'reference.npz')
    hz = audit['ik_reference_hz']
    if float(reference['frequency']) != hz or len(reference['qpos']) != audit['frames']:
        raise ValueError('IK output does not match the sampled human reference')
    manifest = json.loads((canonical / 'manifest.json').read_text())
    manifest.update(
        reference_hz=hz,
        frames=audit['frames'],
        duration_seconds=float(reference['time'][-1]),
        full_capture=(
            audit['original_first_frame'] == 0
            and audit['original_frames'] == manifest['raw_capture_frames']
        ),
        first_source_frame=int(reference['frame_indices'][0]),
        last_source_frame=int(reference['frame_indices'][-1]),
        ik_reference_hz=hz,
        ik_reference_frames=audit['frames'],
        native_reference_ik=True,
        ik_solved_before_upsampling=False,
        ik_frequency_audit=audit,
        note='Human reference sampled before fresh IK; IK, policy and WM use the same frequency.',
    )
    write_json(canonical / 'manifest.json', manifest)
    write_json(canonical / 'ik_frequency.json', audit)
    validate_ik_package(canonical)
