import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from contactforge.tasks.robot.hand import HandConfig, position_control_map
from contactforge.preprocessing.prepared_reference import velocities


def export_semantic_surfaces(model, calibration, output, hand):
    from contactforge.preprocessing.surface_export import NAMES, SemanticSurface

    surface = SemanticSurface(model, calibration, hand)
    groups = np.full((20, max(map(len, surface.groups))), -1, dtype=np.int32)
    for i, group in enumerate(surface.groups):
        groups[i, : len(group)] = group
    arrays = dict(
        names=NAMES, groups=groups, geom_names=[model.geom(g).name for g, _ in surface.patches]
    )
    for i, (_, patch) in enumerate(surface.patches):
        arrays[f"vertices_{i}"] = patch.vertices.astype(np.float32)
        arrays[f"faces_{i}"] = patch.faces.astype(np.int32)
    np.savez_compressed(output, **arrays)


def import_spider(hand_path, destination, physics_hz, *, allow_legacy=False):
    hand = HandConfig.load(hand_path)
    config = hand.values["import"]
    destination = Path(destination)
    scene, trajectory, capture = [Path(config[k]) for k in ("scene", "trajectory", "capture")]
    from contactforge.tasks.symmetry import AxialSymmetry
    from contactforge.preprocessing.ik_contract import validate_ik_package

    contract_path = trajectory.parent / "ik_contract.json"
    contract = None
    if contract_path.exists():
        validate_ik_package(trajectory.parent, hand.values["name"])
        contract = json.loads(contract_path.read_text())
    elif not allow_legacy:
        raise ValueError("Import requires the shared fixed-palm IK output, not a legacy trajectory")

    symmetry_path = Path(config.get("symmetries", scene.parent / "symmetries.json"))
    symmetry = AxialSymmetry(symmetry_path)
    root = ET.parse(scene).getroot()
    from contactforge.tasks.robot.joint_limits import apply_position_limits

    apply_position_limits(root, hand.values["name"])
    compiler = root.find("compiler")
    meshdir = (scene.parent / compiler.get("meshdir", "")).resolve()
    destination.mkdir(parents=True)
    shutil.copy2(symmetry_path, destination / "symmetries.json")

    for i, mesh in enumerate(root.findall("asset/mesh")):
        if mesh.get("file"):
            source = meshdir / mesh.get("file")
            name = f"{i:04d}_{source.name}"
            (destination / "assets").mkdir(exist_ok=True)
            shutil.copy2(source, destination / "assets" / name)
            mesh.set("file", name)
    compiler.set("meshdir", "assets")
    root.find("option").set("timestep", str(1 / physics_hz))
    root.find("option").set("gravity", "0 0 -9.81")
    world = root.find("worldbody")
    removed = set()
    for body in list(world.findall("body")):
        if body.get("mocap") == "true":
            removed.add(body.get("name"))
            world.remove(body)
    equality = root.find("equality")
    if equality is not None:
        for term in list(equality):
            if term.get("body1") in removed or term.get("body2") in removed:
                equality.remove(term)
    for key in root.findall("keyframe"):
        root.remove(key)
    for actuator in list(root.find("actuator")):
        if actuator.get("joint") == hand.values["object_joint"]:
            root.find("actuator").remove(actuator)
    hand.apply_wrist_xml_limits(root)
    ET.indent(root, space="  ")
    (destination / "scene.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
    model = mujoco.MjModel.from_xml_path(str(destination / "scene.xml"))
    n, _ = hand.validate(model)
    with np.load(trajectory) as archive, np.load(capture) as human:
        qpos = archive["qpos"].copy()
        palm_metadata = {
            key: archive[key].copy()
            for key in ("human_palm_pose", "robot_palm_pose", "world_from_capture")
            if key in archive
        }
        hz = float(archive["frequency"])
        assert hz == float(human["frequency"]) and hz in (30, 60, 120, 200, 400)
        frames = human["frame_indices"].copy()
        assert qpos.shape == (len(frames), model.nq)
        np.testing.assert_allclose(qpos[:, n : n + 3], human["qpos_obj_right"][:, :3], atol=1e-6)
        times = human["time"] - human["time"][0]
    qvel = velocities(model, qpos, hz)
    np.savez_compressed(
        destination / "reference.npz",
        qpos=qpos,
        qvel=qvel,
        frequency=hz,
        time=times,
        frame_indices=frames,
        **palm_metadata,
    )
    if contract is not None:
        contract["source_reference_sha256"] = contract["reference_sha256"]
        contract["reference_sha256"] = hashlib.sha256(
            (destination / "reference.npz").read_bytes()
        ).hexdigest()
        (destination / "ik_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        validate_ik_package(destination, hand.values["name"])
    mapping = position_control_map(model)
    lower = np.where(model.actuator_ctrllimited, model.actuator_ctrlrange[:, 0], -np.inf)
    upper = np.where(model.actuator_ctrllimited, model.actuator_ctrlrange[:, 1], np.inf)

    for aid, row in enumerate(mapping):
        ids = np.flatnonzero(row)
        if len(ids) == 1 and model.jnt_limited[ids[0]]:
            bounds = np.sort(model.jnt_range[ids[0]] * row[ids[0]])
            lower[aid], upper[aid] = max(lower[aid], bounds[0]), min(upper[aid], bounds[1])
    control = dict(
        default_q=(qpos[0, :n] @ mapping.T).tolist(),
        action_scale=(
            np.abs(mapping)
            @ np.array(
                [hand.values["control"]["translation_scale"]] * 3
                + [hand.values["control"]["angular_scale"]] * (n - 3)
            )
        ).tolist(),
        target_lower=lower.tolist(),
        target_upper=upper.tolist(),
    )
    (destination / "control.json").write_text(json.dumps(control, indent=2) + "\n")
    values = dict(hand.values)
    (destination / "hand.json").write_text(json.dumps(values, indent=2) + "\n")
    with np.load(config["contact_labels"]) as archive:
        labels = dict(archive)
        np.testing.assert_array_equal(labels["frame_indices"], frames)
    np.savez_compressed(destination / "contact_labels20.npz", **labels)
    metadata = dict(
        frames=len(frames),
        frames_with_positive=int(labels["contact"].any(-1).sum()),
        names=labels["names"].tolist(),
        positive_frames_by_region=dict(
            zip(labels["names"].tolist(), labels["contact"].sum(0).tolist())
        ),
    )
    (destination / "contact_labels20.json").write_text(json.dumps(metadata, indent=2) + "\n")
    export_semantic_surfaces(
        model, config["surface_calibration"], destination / "semantic_surfaces20.npz", hand
    )
    limited = model.jnt_limited[:n].astype(bool)
    violation = np.maximum(
        np.maximum(model.jnt_range[:n, 0] - qpos[:, :n], qpos[:, :n] - model.jnt_range[:n, 1]), 0
    )[:, limited]
    manifest = dict(
        hand=hand.values["name"],
        symmetries_file="symmetries.json",
        symmetries_sha256=symmetry.sha256,
        frames=len(frames),
        reference_hz=hz,
        physics_hz=physics_hz,
        first_source_frame=int(frames[0]),
        last_source_frame=int(frames[-1]),
        duration_seconds=float(times[-1]),
        full_capture=bool(frames[0] == 0),
        source_scene=str(scene),
        source_trajectory=str(trajectory),
        source_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        joint_limit_max_violation=float(violation.max()),
        note="Validated fixed-palm local-finger IK"
        if contract
        else "Explicit legacy import; palm alignment is not certified",
        ik_method=contract["method"] if contract else None,
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
