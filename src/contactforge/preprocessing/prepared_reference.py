import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from contactforge.tasks.robot.hand import HandConfig, position_control_map


def linear(values, source_times, target_times):
    flat = values.reshape(len(values), -1)
    return np.stack([np.interp(target_times, source_times, col) for col in flat.T], -1).reshape(
        (len(target_times), *values.shape[1:])
    )


def rotations(values, source_times, target_times):
    return Slerp(source_times, values)(np.clip(target_times, source_times[0], source_times[-1]))


def velocities(model, qpos, frequency):
    segments = np.empty((len(qpos) - 1, model.nv))
    for i in range(len(segments)):
        mujoco.mj_differentiatePos(model, segments[i], 1 / frequency, qpos[i], qpos[i + 1])
    objects = []
    for joint in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        q, v = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        matrices = Rotation.from_quat(qpos[:, [q + 4, q + 5, q + 6, q + 3]]).as_matrix()
        segments[:, v + 3 : v + 6] = np.einsum(
            "tij,tj->ti", matrices[:-1], segments[:, v + 3 : v + 6]
        )
        objects.append((v, matrices))
    value = np.concatenate((segments[:1], (segments[:-1] + segments[1:]) / 2, segments[-1:]))
    for v, matrices in objects:
        value[:, v + 3 : v + 6] = np.einsum("tji,tj->ti", matrices, value[:, v + 3 : v + 6])
    return value


def prepare(source, destination, rate, hand_path, keep_intermediates=False):
    source, destination = Path(source), Path(destination)
    if (source / "objects.json").is_file():
        from contactforge.preprocessing.multi_object import prepare as prepare_multiple

        return prepare_multiple(source, destination, rate, hand_path, keep_intermediates)
    hand = HandConfig.load(hand_path)
    from contactforge.tasks.symmetry import AxialSymmetry

    symmetry = AxialSymmetry(source / "symmetries.json")
    with np.load(source / "reference.npz") as archive:
        original = {key: archive[key] for key in archive.files}
    hz = float(original["frequency"])
    source_hz, control_hz = rate["source_hz"], rate["control_hz"]
    source_manifest = json.loads((source / "manifest.json").read_text())
    native_ik = source_manifest.get("native_reference_ik") is True
    if native_ik and not source_manifest.get("ik_reference_hz") == source_hz == hz:
        raise ValueError(
            "IK was solved for another reference frequency; regenerate IK for this experiment"
        )
    if not (0 < source_hz <= hz and 0 < control_hz <= hz):
        raise ValueError(
            "Source and control rates must be positive and no greater than the canonical frequency"
        )
    solved_sparse = source_manifest.get("ik_solved_before_upsampling") is True
    if solved_sparse:
        if source_manifest.get("ik_reference_hz") != source_hz or control_hz != hz:
            raise ValueError(
                "IK was solved for another reference frequency; regenerate IK for this experiment"
            )
        from contactforge.preprocessing.ik_contract import validate_ik_package

        validate_ik_package(source, hand.values["name"])

    unchanged_reference = solved_sparse or source_hz == control_hz == hz
    sample_stride, output_stride = hz / (hz if solved_sparse else source_hz), round(hz / control_hz)
    exact_output_stride = output_stride >= 1 and output_stride * control_hz == hz
    from contactforge.tasks.robot.joint_limits import (
        apply_model_position_limits,
        apply_position_limits,
    )

    model = mujoco.MjModel.from_xml_path(str(source / "scene.xml"))
    apply_model_position_limits(model, hand.values["name"])
    n, _ = hand.validate(model)
    assert rate["physics_hz"] >= control_hz
    assert rate["record_hz"] in (control_hz, hz)
    assert rate["record_hz"] % control_hz == 0
    times = original["time"]
    np.testing.assert_allclose(np.diff(times), 1 / hz, atol=1e-10)
    exact_stride = float(sample_stride).is_integer()
    if exact_stride:
        sample_stride = int(sample_stride)
        indices = np.arange(0, len(times), sample_stride)
        source_times = times[indices]
    else:
        source_times = (
            times[0]
            + np.arange(int(np.floor((times[-1] - times[0]) * source_hz + 1e-9)) + 1) / source_hz
        )
        indices = np.rint((source_times - times[0]) * hz).astype(int).clip(0, len(times) - 1)
    if len(source_times) < 2:
        raise ValueError("Reference is too short for the requested source frequency")
    if exact_output_stride:
        target_indices = np.arange(0, len(times), output_stride)
        target_times = times[target_indices]
    else:
        target_times = (
            times[0]
            + np.arange(int(np.floor((times[-1] - times[0]) * control_hz + 1e-9)) + 1) / control_hz
        )

        target_indices = np.rint((target_times - times[0]) * hz).astype(int).clip(0, len(times) - 1)
    if len(target_times) < 2:
        raise ValueError("Reference is too short for the requested control frequency")

    def sample_values(value):
        return value[indices] if exact_stride else linear(value, times, source_times)

    samples = sample_values(original["qpos"])
    signs = np.array(hand.values["wrist_angle_signs"])
    sequence = hand.values["wrist_euler"]
    if not exact_stride:
        samples[:, 3:6] = (
            np.unwrap(
                rotations(
                    Rotation.from_euler(sequence, original["qpos"][:, 3:6] * signs),
                    times,
                    source_times,
                ).as_euler(sequence),
                axis=0,
            )
            * signs
        )
        samples[:, n + 3 :] = rotations(
            Rotation.from_quat(original["qpos"][:, [n + 4, n + 5, n + 6, n + 3]]),
            times,
            source_times,
        ).as_quat()[:, [3, 0, 1, 2]]
    values = {
        key: value[target_indices] if value.ndim and len(value) == len(times) else value
        for key, value in original.items()
    }
    if unchanged_reference:
        qpos = original["qpos"].copy()
    else:
        qpos = linear(samples, source_times, target_times)
        signs = np.array(hand.values["wrist_angle_signs"])
        sequence = hand.values["wrist_euler"]
        wrist = rotations(
            Rotation.from_euler(sequence, samples[:, 3:6] * signs), source_times, target_times
        )
        qpos[:, 3:6] = np.unwrap(wrist.as_euler(sequence), axis=0) * signs
        pen = rotations(
            Rotation.from_quat(samples[:, [n + 4, n + 5, n + 6, n + 3]]), source_times, target_times
        )
        quat = pen.as_quat()[:, [3, 0, 1, 2]]
        for i in range(1, len(quat)):
            if np.dot(quat[i - 1], quat[i]) < 0:
                quat[i] *= -1
        qpos[:, n + 3 :] = quat

        if source_hz == control_hz:
            qpos = samples.copy()
        values["qvel"] = velocities(model, qpos, control_hz)
        if "human_palm_pose" in original:
            palm = sample_values(original["human_palm_pose"])
            if not exact_stride:
                palm[:, :3, :3] = rotations(
                    Rotation.from_matrix(original["human_palm_pose"][:, :3, :3]),
                    times,
                    source_times,
                ).as_matrix()
            global_pose = np.tile(np.eye(4), (len(target_times), 1, 1))
            global_pose[:, :3, 3] = linear(palm[:, :3, 3], source_times, target_times)
            global_pose[:, :3, :3] = rotations(
                Rotation.from_matrix(palm[:, :3, :3]), source_times, target_times
            ).as_matrix()
            values["human_palm_pose"] = global_pose
    values.update(
        qpos=qpos,
        frequency=np.array(float(control_hz)),
        time=target_times,
        frame_indices=original["frame_indices"][target_indices],
    )

    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=None if keep_intermediates else shutil.ignore_patterns("_work"),
    )
    from contactforge.preprocessing.table_alignment import apply_reference_table

    if (source / 'table_alignment.json').is_file() or source_manifest.get('table_alignment'):
        apply_reference_table(destination)

    scene_path = destination / "scene.xml"
    tree = ET.parse(scene_path)
    apply_position_limits(tree.getroot(), hand.values["name"])
    tree.getroot().find("option").set("timestep", str(1 / rate["physics_hz"]))
    hand.apply_wrist_xml_limits(tree.getroot())
    tree.write(scene_path, encoding="unicode")
    control_path = destination / "control.json"
    control = json.loads(control_path.read_text())
    apply_model_position_limits(model, hand.values["name"], control)
    mapping = position_control_map(model)
    scale = [hand.values["control"]["translation_scale"]] * 3
    scale += [hand.values["control"]["angular_scale"]] * (n - 3)
    control["action_scale"] = (abs(mapping) @ np.array(scale)).tolist()
    control_path.write_text(json.dumps(control, indent=2) + "\n")
    config = dict(hand.values)
    (destination / "hand.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez_compressed(destination / "reference.npz", **values)
    right = np.searchsorted(source_times, target_times).clip(0, len(source_times) - 1)
    left = (right - 1).clip(0)
    nearest = np.where(
        abs(target_times - source_times[left]) <= abs(target_times - source_times[right]),
        left,
        right,
    )
    for name in ("contact_labels", "contact_labels20"):
        path = source / (name + ".npz")
        if not path.exists():
            continue
        with np.load(path) as archive:
            labels = {}
            for key in archive.files:
                value = archive[key]
                if key == "frame_indices":
                    labels[key] = values["frame_indices"]
                elif key != 'names' and value.ndim and len(value) == len(times):
                    if unchanged_reference:
                        labels[key] = value
                    elif value.dtype.kind in "biu":
                        labels[key] = value[indices][nearest]
                    else:
                        labels[key] = linear(sample_values(value), source_times, target_times)
                        if key == "normal":
                            norm = np.linalg.norm(labels[key], axis=-1, keepdims=True)
                            labels[key] /= np.maximum(norm, 1e-12)
                else:
                    labels[key] = value
        from contactforge.tasks.contact.state import DEFAULT_CUTOFF, add_contact_labels

        if 'distance' in labels:
            add_contact_labels(labels, float(labels.get('contact_cutoff_m', DEFAULT_CUTOFF)))
        np.savez_compressed(destination / (name + ".npz"), **labels)
        metadata_path = destination / (name + ".json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        metadata.update(
            frames=len(target_times),
            frequency=control_hz,
            source_sampling_hz=source_hz,
            frames_with_positive=int(labels["contact"].any(-1).sum()),
            positive_frames_by_region=dict(
                zip(labels["names"].tolist(), labels["contact"].sum(0).tolist())
            ),
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    audit = dict(
        hand=hand.values["name"],
        source_hz=source_hz,
        control_hz=control_hz,
        physics_hz=rate["physics_hz"],
        record_hz=rate["record_hz"],
        frames=len(qpos),
        retained_frames=len(indices),
        sampling_method="integer_decimation"
        if exact_stride and exact_output_stride
        else "uniform_time_linear_slerp",
        canonical_hz=hz,
        source_sample_times_seconds=source_times.tolist(),
        tail_hold_seconds=float(max(0, target_times[-1] - source_times[-1])),
        canonical_reference=str(source.resolve()),
        canonical_sha256=hashlib.sha256((source / "reference.npz").read_bytes()).hexdigest(),
        symmetries_file="symmetries.json",
        symmetries_sha256=symmetry.sha256,
        reference_sha256=hashlib.sha256((destination / "reference.npz").read_bytes()).hexdigest(),
    )
    if native_ik and unchanged_reference:
        audit.update(
            sampling_method="human_downsample_fresh_native_ik",
            ik_reference_hz=hz,
            native_reference_ik=True,
        )
    if solved_sparse:
        audit.update(
            sampling_method="human_downsample_fresh_ik_upsample400",
            ik_reference_hz=source_hz,
            ik_solved_before_upsampling=True,
            retained_frames=source_manifest["ik_reference_frames"],
            source_sample_times_seconds=source_manifest["ik_reference_sample_times_seconds"],
            tail_hold_seconds=source_manifest["ik_frequency_audit"]["tail_hold_seconds"],
        )
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(
        audit,
        reference_hz=control_hz,
        source_frame_stride=output_stride if exact_output_stride else None,
        reference_export_sha256=audit["reference_sha256"],
        source_sampling_hz=source_hz,
        source_sampling_stride=hz / source_hz,
        source_retained_frames=audit["retained_frames"],
        upsampled_reference=source_hz < control_hz,
        original_source_frames=len(times),
        last_source_frame=int(values["frame_indices"][-1]),
        duration_seconds=float(target_times[-1]),
        full_capture=bool(manifest.get("full_capture", False)),
    )
    if native_ik and not unchanged_reference:
        manifest.update(native_reference_ik=False, source_native_reference_ik=True)
    for key in ("fixed_ik_audit", "training_package_audit"):
        if key in manifest:
            manifest["source_" + key] = manifest.pop(key)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    ik_contract = destination / "ik_contract.json"
    if ik_contract.exists():
        ik_contract.rename(destination / "source_ik_contract.json")
    audit_path = destination / "new_ik_audit.json"
    if audit_path.exists():
        audit_path.rename(destination / "source_new_ik_audit.json")
    (destination / "resampling.json").write_text(json.dumps(audit, indent=2) + "\n")
    assert np.isfinite(qpos).all() and np.isfinite(values["qvel"]).all()
    return audit
