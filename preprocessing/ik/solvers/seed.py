import json
import hashlib
import shutil
import time
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from contactforge.tasks.robot.hand import position_control_map
from solvers.mapping import (
    point_position,
    prescribed_wrist,
    robot_targets,
    validate_mapping,
)
from solvers.bounded import BoundedIK


class RetargetIK(BoundedIK):
    def __init__(self, model, adapter, motion, iterations, ignored_table_geoms=(), options=None):
        self.settings = options or {}
        validate_mapping(motion, model, adapter)
        self.model, self.adapter = model, adapter
        self.ignored_table_geoms = {model.geom(name).id for name in ignored_table_geoms}
        self.table_geoms = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
        self.options = SimpleNamespace(
            bounded_iterations=iterations, penetration_tolerance=self.settings.get("penetration_tolerance", 0.003)
        )
        self.mocap_ids = np.array([], dtype=int)
        joints = [
            model.joint(n).id for f in adapter["fingers"].values() for n in f["joints"]
        ]
        root_joints = {model.joint(n).id for n in adapter["wrist_joints"]}
        object_joint = model.joint(adapter["object_joint"]).id
        expected = set(range(model.njnt)) - root_joints - {object_joint}
        if set(joints) != expected:
            raise ValueError("Adapter must configure every finger joint exactly once")
        self.qadr, self.vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.lower = np.where(
            model.jnt_limited[joints], model.jnt_range[joints, 0], -np.inf
        )
        self.upper = np.where(
            model.jnt_limited[joints], model.jnt_range[joints, 1], np.inf
        )
        self.step = np.full(len(joints), self.settings.get("joint_step", 0.12))
        self.frame_step = np.full(len(joints), self.settings.get("joint_step", 0.12))
        mapping = position_control_map(model)

        limited = model.actuator_ctrllimited.astype(bool) & (
            abs(mapping[:, self.qadr]).sum(1) > 0
        )
        self.control = mapping[limited][:, self.qadr]
        self.ctrl_bounds = model.actuator_ctrlrange[limited]
        self.points = [f["points"] for f in adapter["fingers"].values()]
        self.point_bodies = [
            [
                int(model.site(p["name"]).bodyid[0])
                if p["kind"] == "site"
                else model.body(p["name"]).id
                for p in chain
            ]
            for chain in self.points
        ]
        self.contact_indices, self.groups, self.probes, self.probe_mocap = (
            [],
            [],
            [],
            [],
        )
        for chain in adapter["fingers"].values():
            for region in chain["contact_regions"]:
                name = region["human_region"]
                self.contact_indices.append(
                    motion["contact_names"].tolist().index(name)
                )
                self.groups.append([model.geom(n).id for n in region["geoms"]])
                self.probes.append(model.geom("retarget_probe_" + name).id)
                self.probe_mocap.append(
                    int(model.body("retarget_probe_" + name).mocapid[0])
                )
        self.object_joint = model.joint(adapter["object_joint"]).id
        self.object_qadr = int(model.jnt_qposadr[self.object_joint])
        self.palm_site = model.site(adapter["palm_site"]).id

    def pin_objects(self, data, targets):
        data.qpos[self.object_qadr : self.object_qadr + 7] = self.object_pose

    def terms(self, data, targets, contact, previous):
        mujoco.mj_forward(self.model, data)
        rotation, origin = self.palm_pose[:3, :3], self.palm_pose[:3, 3]
        residual, jac, positions, directions = [], [], [], []
        for f, chain in enumerate(self.points):
            points = np.array([point_position(self.model, data, p) for p in chain])
            js = np.array(
                [
                    self.point_jacobian(data, p, b)
                    for p, b in zip(points, self.point_bodies[f])
                ]
            )
            local = (points - origin) @ rotation
            local_jac = np.einsum("ij,njk->nik", rotation.T, js)

            errors = local[1:] - self.target_local[f, 1:]
            residual.append((errors / self.settings.get("position_std", 0.02)).ravel())
            jac.append((local_jac[1:] / self.settings.get("position_std", 0.02)).reshape(-1, len(self.qadr)))
            positions.append(np.linalg.norm(errors, axis=-1))
            for j in range(len(chain) - 1):
                v = local[j + 1] - local[j]
                length = max(np.linalg.norm(v), 1e-8)
                direction = v / length
                goal = self.target_local[f, j + 1] - self.target_local[f, j]
                goal /= max(np.linalg.norm(goal), 1e-8)
                residual.append((direction - goal) / self.settings.get("direction_std", 0.5))
                jac.append(
                    (np.eye(3) - np.outer(direction, direction))
                    @ (local_jac[j + 1] - local_jac[j])
                    / (length * self.settings.get("direction_std", 0.5))
                )
                directions.append(float(np.arccos(np.clip(direction @ goal, -1, 1))))
        contact_errors = []
        for k in np.flatnonzero(contact["contact"]):
            best = None
            for geom in self.groups[k]:
                witnesses = np.zeros(6)
                mujoco.mj_geomDistance(
                    self.model, data, geom, self.probes[k], 1.0, witnesses
                )
                if not np.any(witnesses):
                    continue
                point = witnesses[:3].copy()
                error = point - contact["world"][k]
                distance = np.linalg.norm(error)
                if best is None or distance < best[0]:
                    best = distance, geom, point, error
            if best is not None:
                distance, geom, point, error = best

                residual.append(error / self.settings.get("contact_std", 0.01))
                jac.append(
                    self.point_jacobian(data, point, int(self.model.geom_bodyid[geom]))
                    / self.settings.get("contact_std", 0.01)
                )
                contact_errors.append(float(distance))
        collision_jac, collision_lower, movable_depths, fixed_depths = [], [], [], []
        ignored_depth = 0.0
        for c in data.contact:
            g1, g2 = map(int, c.geom)

            if ((g1 in self.ignored_table_geoms and g2 in self.table_geoms)
                    or (g2 in self.ignored_table_geoms and g1 in self.table_geoms)):
                ignored_depth = max(ignored_depth, -float(c.dist))
                continue
            j1 = self.point_jacobian(data, c.pos, int(self.model.geom_bodyid[g1]))
            j2 = self.point_jacobian(data, c.pos, int(self.model.geom_bodyid[g2]))
            row = c.frame[:3] @ (j2 - j1)
            depth = max(0.0, -float(c.dist))
            if np.linalg.norm(row) < 1e-10:
                fixed_depths.append(depth)
                continue
            movable_depths.append(depth)
            collision_jac.append(row)
            collision_lower.append(-self.options.penetration_tolerance - c.dist)
            if c.dist < 0:
                residual.append(np.array([self.settings.get("collision_weight", 100.0) * c.dist]))
                jac.append(self.settings.get("collision_weight", 100.0) * row[None])
        if previous is not None:
            residual.append(self.settings.get("smooth_weight", 0.2) * (data.qpos[self.qadr] - previous[self.qadr]))
            jac.append(self.settings.get("smooth_weight", 0.2) * np.eye(len(self.qadr)))
        residual, jac = np.concatenate(residual), np.vstack(jac)
        q = data.qpos[self.qadr]
        control = self.control @ q
        joint_violation = max(
            0.0, float(np.max(np.maximum(self.lower - q, q - self.upper)))
        )
        control_violation = max(
            0.0,
            float(
                np.max(
                    np.maximum(
                        self.ctrl_bounds[:, 0] - control,
                        control - self.ctrl_bounds[:, 1],
                    ),
                    initial=0,
                )
            ),
        )
        depth = max(movable_depths, default=0.0)
        fixed_depth = max(fixed_depths, default=0.0)
        wrist_pos = float(np.linalg.norm(data.site_xpos[self.palm_site] - origin))
        wrist_angle = float(
            Rotation.from_matrix(
                rotation.T @ data.site_xmat[self.palm_site].reshape(3, 3)
            ).magnitude()
        )
        metrics = dict(
            score=float(residual @ residual),
            penetration_m=depth,
            fixed_body_penetration_m=fixed_depth,
            ignored_wrist_table_penetration_m=ignored_depth,
            joint_limit_violation=joint_violation,
            control_limit_violation=control_violation,
            passed=bool(
                depth <= self.options.penetration_tolerance
                and joint_violation < 1e-7
                and control_violation < 1e-7
            ),
            local_point_errors_m=np.asarray(positions).tolist(),
            bone_angle_errors_rad=directions,
            contact_error_m=contact_errors,
            wrist_position_error_m=wrist_pos,
            wrist_angle_error_rad=wrist_angle,
        )

        metrics["physical_passed"] = (
            metrics["passed"] and fixed_depth <= self.options.penetration_tolerance
        )
        metrics["tracking_passed"] = bool(
            max(np.ravel(positions)) <= 0.02 and wrist_pos < 1e-6 and wrist_angle < 1e-6
        )
        return (
            residual,
            jac,
            np.asarray(collision_jac).reshape(-1, len(q)),
            np.asarray(collision_lower),
            metrics,
        )


def prepare_model(scene, adapter):
    spec = mujoco.MjSpec.from_file(str(scene.resolve()))
    spec.compiler.meshdir = str((scene.parent / spec.compiler.meshdir).resolve())
    for chain in adapter["fingers"].values():
        for region in chain["contact_regions"]:
            name = "retarget_probe_" + region["human_region"]
            b = spec.worldbody.add_body(name=name, mocap=True)
            b.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[1e-5, 0, 0],
                contype=0,
                conaffinity=0,
                group=5,
            )
    model = spec.compile()
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    return model


def solve(motion_path, scene, adapter_path, output, iterations, ignored_table_geoms=(), options=None):
    with np.load(motion_path, allow_pickle=False) as archive:
        motion = dict(archive)
    adapter = json.loads(adapter_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    model = prepare_model(scene, adapter)
    palms, local, original, geometry = robot_targets(motion, model, adapter)
    start, stop = 0, len(palms)
    wrist_adr, wrist = prescribed_wrist(model, adapter, palms[start:stop])
    solver = RetargetIK(model, adapter, motion, iterations, ignored_table_geoms, options)

    np.savez_compressed(
        output / "robot_targets.npz",
        palm_pose=palms,
        keypoints_local=local,
        human_keypoints_local=original,
        frame_indices=motion["frame_indices"],
        object_pose=motion["object_pose"],
    )
    (output / "adapter.json").write_text(json.dumps(adapter, indent=2) + "\n")
    (output / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    poses, records, previous = [], [], None
    began = time.monotonic()
    with (output / "diagnostics.jsonl").open("w") as log:
        for i, frame in enumerate(range(start, stop)):
            solver.palm_pose, solver.target_local = palms[frame], local[frame]
            solver.object_pose = motion["object_pose"][frame]
            initial = model.qpos0.copy() if previous is None else previous.copy()
            initial[wrist_adr] = wrist[i]
            initial[solver.object_qadr : solver.object_qadr + 7] = solver.object_pose
            contact = dict(
                contact=motion["contact"][frame, solver.contact_indices],
                world=motion["contact_world"][frame, solver.contact_indices],
            )
            solver.options.bounded_iterations = (
                max(solver.settings.get("first_frame_iterations", 100), iterations) if i == 0 else iterations
            )
            result = solver.solve(initial, np.zeros((0, 7)), contact, previous)
            previous = result["qpos"].copy()
            np.testing.assert_array_equal(previous[wrist_adr], wrist[i])
            np.testing.assert_array_equal(
                previous[solver.object_qadr : solver.object_qadr + 7],
                solver.object_pose,
            )
            poses.append(previous)
            record = {k: v for k, v in result.items() if k not in ("qpos", "trace")}
            record.update(
                frame=int(motion["frame_indices"][frame]),
                time_s=float(motion["time"][frame]),
            )
            records.append(record)
            log.write(json.dumps(record) + "\n")
            if i % 200 == 0 or frame == stop - 1:
                log.flush()
                progress = dict(
                    frames=i + 1,
                    total=stop - start,
                    elapsed_s=time.monotonic() - began,
                    point_error_mm=float(
                        np.mean(record["local_point_errors_m"]) * 1000
                    ),
                    penetration_mm=record["penetration_m"] * 1000,
                )
                (output / "progress.json").write_text(
                    json.dumps(progress, indent=2) + "\n"
                )
                print(json.dumps(progress), flush=True)
    qpos = np.asarray(poses)
    qvel = np.zeros((len(qpos), model.nv))
    hz = float(motion["frequency"])
    for i in range(len(qpos) - 1):
        mujoco.mj_differentiatePos(model, qvel[i], 1 / hz, qpos[i], qpos[i + 1])
    if len(qvel) > 1:
        qvel[-1] = qvel[-2]
    assert np.isfinite(qpos).all() and np.isfinite(qvel).all()
    np.savez_compressed(
        output / "reference.npz",
        qpos=qpos,
        qvel=qvel,
        time=motion["time"][start:stop],
        frequency=hz,
        frame_indices=motion["frame_indices"][start:stop],
        human_palm_pose=motion["palm_pose"][start:stop],
        robot_palm_pose=palms[start:stop],
        world_from_capture=motion["world_from_capture"],
    )

    shutil.copy2(scene, output / "scene.xml")
    assets = scene.parent / "assets"
    if assets.exists() and not (output / "assets").exists():
        (output / "assets").symlink_to(assets.resolve(), target_is_directory=True)
    errors = np.array([r["local_point_errors_m"] for r in records])
    summary = dict(
        frames=len(qpos),
        first_source_frame=int(motion["frame_indices"][start]),
        last_source_frame=int(motion["frame_indices"][stop - 1]),
        frequency=hz,
        source_motion=str(motion_path.resolve()),
        source_scene=str(scene.resolve()),
        robot=adapter["name"],
        finger_dofs=len(solver.qadr),
        wrist_prescribed=True,
        local_point_mean_error_mm=float(errors.mean() * 1000),
        local_point_p95_error_mm=float(np.percentile(errors, 95) * 1000),
        per_finger_point_error_mm=dict(
            zip(adapter["fingers"], (errors.mean((0, 2)) * 1000).tolist())
        ),
        wrist_max_error_m=max(r["wrist_position_error_m"] for r in records),
        wrist_max_angle_rad=max(r["wrist_angle_error_rad"] for r in records),
        joint_limit_max_violation=max(r["joint_limit_violation"] for r in records),
        ignored_wrist_table_geoms=list(ignored_table_geoms),
        ignored_wrist_table_max_penetration_mm=1000 * max(r["ignored_wrist_table_penetration_m"] for r in records),
        physical_fail_frames=sum(not r["physical_passed"] for r in records),
        tracking_fail_frames=sum(not r["tracking_passed"] for r in records),
        elapsed_s=time.monotonic() - began,
        dynamic_execution_validated=False,
    )
    contract = {
        "version": 1, "method": "prescribed_palm_local_bone_lengths",
        "hand": adapter["name"], "palm_site": adapter["palm_site"],
        "human_palm_from_robot_palm": adapter["human_palm_from_robot_palm"],
        "motion_sha256": hashlib.sha256(motion_path.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256((output / "reference.npz").read_bytes()).hexdigest(),
        "optimization_joints": [model.joint(int(j)).name for j in model.dof_jntid[solver.vadr]],
        "prescribed_joints": adapter["wrist_joints"],
        "geometry": geometry,
    }
    (output / "ik_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    summary["ik_method"] = contract["method"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
