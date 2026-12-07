import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import osqp
from scipy import sparse
import torch

from contactforge.tasks.env_cfgs import RewardCfg
from contactforge.tasks.robot.hand import position_control_map
from contactforge.tasks.single_object import SingleObjectTask
from solvers.mapping import map_pen_relative, prescribed_wrist

METHOD = "pen_relative_fixed_tip"


def bounded_sequence(q, lower, upper, step, options=None):
    options = options or {}
    """Project the whole sequence onto joint and inter-frame velocity bounds."""
    n, d = q.shape
    difference = sparse.diags(
        [-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc"
    )
    second = difference[1:] - difference[:-1]
    constraints = sparse.vstack([sparse.eye(n), difference], format="csc")
    hessian = sparse.eye(n) + options.get("projection_smooth_weight", 0.2) * (second.T @ second)
    scale = max(1.0, float(np.median(hessian.diagonal())))
    projected = np.empty_like(q)
    for j in range(d):
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.triu(hessian / scale, format="csc"),
            q=-q[:, j] / scale,
            A=constraints,
            l=np.r_[np.full(n, lower[j]), np.full(n - 1, -step[j])],
            u=np.r_[np.full(n, upper[j]), np.full(n - 1, step[j])],
            verbose=False,
            eps_abs=options.get("projection_tolerance", 2e-7),
            eps_rel=options.get("projection_tolerance", 2e-7),
            max_iter=options.get("projection_max_iterations", 50000),
            polishing=True,
        )
        solver.warm_start(x=q[:, j])
        result = solver.solve(raise_error=False)
        if result.info.status_val not in (1, 2):
            raise RuntimeError(result.info.status)
        projected[:, j] = result.x
    return projected


def geometry(model, hand):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    palm = model.site(hand['ik']['palm_site']).id
    origin, rotation = data.site_xpos[palm], data.site_xmat[palm].reshape(3, 3)
    chains, bodies, offsets = [], [], []
    for finger in hand["fingers"].values():
        points = [data.xpos[model.body(finger["surface_bones"][0]).id]]
        for point in [*finger["points"][:2], {"site": finger["tip_site"]}]:
            if "site" in point:
                site = model.site(point["site"]).id
                points.append(data.site_xpos[site])
                bodies.append(int(model.site_bodyid[site]))
                offsets.append(model.site_pos[site].copy())
            else:
                body = model.body(point["body"]).id
                points.append(data.xpos[body])
                bodies.append(body)
                offsets.append(point.get("offset", [0, 0, 0]))
        chains.append((np.asarray(points) - origin) @ rotation)
    return (
        np.asarray(chains),
        np.asarray(bodies).reshape(5, 3),
        np.asarray(offsets).reshape(5, 3, 3),
    )


def objective(mdp, q, frames, goal, point_bodies, point_offsets, options=None):
    options = options or {}
    state = list(mdp.ref_state(frames))
    state[4] = q
    poses = mdp.kin(q)
    positions, rotations = poses
    points = positions[:, point_bodies] + (
        rotations[:, point_bodies] @ point_offsets[..., None]
    ).squeeze(-1)
    error = (points - goal).square().sum(-1)
    tracking = (error[:, :, 2] / options.get("tip_std", 0.01)**2).mean() + options.get("intermediate_weight", 0.15) * (
        error[:, :, :2] / options.get("intermediate_std", 0.02)**2
    ).mean()
    if mdp.cfg.contact_tracking:
        labels = mdp.contact_labels[frames]
        if hasattr(mdp, 'objects'):
            from contactforge.tasks.multi_object import object_state
            pairs = [task.contact_quality(object_state(state, i), frames, poses)
                     for i, task in enumerate(mdp.objects)]
            labels = torch.cat([pair[0] for pair in pairs], -1)
            gaps = torch.cat([pair[1] for pair in pairs], -1)
        elif mdp.cfg.contact_surface == 'semantic20':
            gaps = mdp.contact.gaps(state, mdp.kin, labels, mdp.contact_targets(state, frames),
                                    cutoff=1000.0, poses=poses)
        else:
            gaps = mdp.contact.gaps(state, mdp.kin, labels)
    else:
        labels = torch.zeros((len(q), 1), device=q.device, dtype=torch.bool)
        gaps = torch.zeros_like(labels, dtype=q.dtype)
    depths = mdp.collision.depths(state, mdp.kin, poses) if mdp.collision is not None else q.new_zeros((len(q), 1))
    contact = torch.relu(gaps - mdp.cfg.contact_gap_tolerance) / mdp.cfg.contact_gap_std
    contact = ((contact.square() * labels).sum(-1) / labels.sum(-1).clamp_min(1)).mean()
    collision = (
        (torch.relu(depths - mdp.cfg.penetration_tolerance) / mdp.cfg.penetration_scale)
        .square()
        .sum(-1)
        .mean()
    )
    smooth = (torch.diff(q[:, 6:], n=2, dim=0) / options.get("smooth_std", 0.01)).square().mean()
    return (
        tracking + options.get("contact_weight", 0.64) * contact
        + options.get("collision_weight", 2.0) * collision + options.get("smooth_weight", 0.01) * smooth,
        error,
        labels,
        gaps,
        depths,
    )


def optimize(mdp, wrist, mapped, point_bodies, point_offsets, steps=600, report=None, options=None):
    options = options or {}
    frames = torch.arange(mdp.length, device=mdp.device)
    q0 = mdp.qpos[:, : mdp.num_joints].clone()
    q0[:, :6] = torch.as_tensor(wrist, device=mdp.device, dtype=torch.float32)
    goal = torch.as_tensor(
        mapped["target_world"][:, :, 1:], device=mdp.device, dtype=torch.float32
    )
    bodies = torch.as_tensor(point_bodies, device=mdp.device)
    offsets = torch.as_tensor(point_offsets, device=mdp.device, dtype=torch.float32)
    lower, upper = (v[6:].cpu().double().numpy() for v in (mdp.hard_lo, mdp.hard_hi))
    if not mdp.cfg.hard_joint_limits:
        lower, upper = np.full_like(lower, -np.inf), np.full_like(upper, np.inf)
    step = (mdp.motion_limits.velocity.cpu().double().numpy() / mdp.frequency
            * options.get("velocity_margin", 0.9998) if mdp.cfg.hard_velocity_limits
            else np.full(q0.shape[1] - 6, np.inf))
    schedule = options.get("lr_schedule", [[0, .012], [250, .004], [450, .001]])
    fingers = torch.nn.Parameter(q0[:, 6:].clone())
    optimizer = torch.optim.Adam([fingers], lr=schedule[0][1])
    best, best_score = None, float("inf")

    for i in range(steps + 1):
        interval = options.get("projection_interval", 10) if i < steps - options.get("dense_projection_tail", 30) else 1
        project = i % interval == 0 or i == steps
        if project:
            projected = bounded_sequence(
                fingers.detach().cpu().double().numpy(), lower, upper, step, options
            )
            with torch.no_grad():
                fingers.copy_(torch.as_tensor(projected, device=mdp.device))
        q = torch.cat((q0[:, :6], fingers), -1)
        values = objective(mdp, q, frames, goal, bodies, offsets, options)
        loss = values[0]
        if project and float(loss.detach()) < best_score:
            best_score = float(loss.detach())
            best = fingers.detach().cpu().double().numpy().copy()
        if report is not None and (i % options.get("report_every", 25) == 0 or i == steps):
            report(i, values)
        if i == steps:
            break
        optimizer.param_groups[0]["lr"] = (
            next(lr for start, lr in reversed(schedule) if i >= start)
        )
        optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(fingers.grad).all():
            raise ValueError("Non-finite IK gradient")
        optimizer.step()
        with torch.no_grad():
            if mdp.cfg.hard_joint_limits:
                fingers.clamp_(mdp.hard_lo[6:], mdp.hard_hi[6:])
    q0[:, 6:] = torch.as_tensor(best, device=mdp.device, dtype=torch.float32)
    if report is not None:
        report("selected", objective(mdp, q0, frames, goal, bodies, offsets, options))
    return best


def refine(canonical, device, steps, reward_config, options):
    canonical = Path(canonical)
    work = canonical / "_work"
    output = work / "pen_relative"
    output.mkdir()
    ref = dict(np.load(canonical / "reference.npz"))
    if len(ref["qpos"]) < 3 or steps < 0:
        raise ValueError(
            "Temporal IK needs at least three frames and nonnegative steps"
        )
    contract = json.loads((canonical / "ik_contract.json").read_text())
    if contract["method"] != "prescribed_palm_local_bone_lengths":
        raise ValueError(
            "Use the original local IK seed, not an already refined reference"
        )
    adapter = json.loads((work / "ik/adapter.json").read_text())
    targets = dict(np.load(work / "ik/robot_targets.npz"))
    calibration = np.asarray(adapter["human_palm_from_robot_palm"])
    cfg = RewardCfg(**reward_config)
    mdp = SingleObjectTask(canonical, device, cfg, goal_stride=1)
    from contactforge.tasks.robot.scene import load_scene
    model = load_scene(canonical / "scene.xml", cfg.ignore_wrist_table_penetration)
    chains, bodies, offsets = geometry(model, mdp.hand.values)
    human = (
        targets["human_keypoints_local"] @ calibration[:3, :3].T + calibration[:3, 3]
    )
    human_palm = targets["palm_pose"] @ np.linalg.inv(calibration)
    mapped = map_pen_relative(
        human, human_palm, targets["object_pose"], chains, calibration
    )
    qadr, wrist = prescribed_wrist(model, adapter, mapped["root_pose"])
    np.testing.assert_array_equal(qadr, np.arange(6))
    np.savez_compressed(output / "mapping_targets.npz", **mapped)
    np.savez_compressed(output / "source_reference.npz", **ref)
    history, began = [], time.monotonic()

    def report(stage, values):
        loss, error, labels, gaps, depths = (v.detach() for v in values)
        row = dict(
            stage=stage,
            loss=float(loss),
            elapsed_s=time.monotonic() - began,
            tip_error_mm=float(error[:, :, 2].sqrt().mean() * 1000),
            contact_gap_mm=float(gaps[labels].mean() * 1000) if labels.any() else None,
            penetration_mean_mm=(depths.mean(0) * 1000).tolist(),
            penetration_max_mm=(depths.max(0).values * 1000).tolist(),
        )
        history.append(row)
        (output / "progress.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(row), flush=True)

    best = optimize(mdp, wrist, mapped, bodies, offsets, steps, report, options)
    n = mdp.num_joints
    ref["qpos"][:, :6], ref["qpos"][:, 6:n] = wrist, best

    ref["qvel"][:-1, :n] = np.diff(ref["qpos"][:, :n], axis=0) * mdp.frequency
    ref["qvel"][-1, :n] = ref["qvel"][-2, :n]
    ref["robot_palm_pose"] = mapped["root_pose"]
    ref["root_translation"] = mapped["root_translation"]
    ratio = (float(np.max(abs(ref["qvel"][:, 6:n]) / mdp.motion_limits.velocity.cpu().numpy()))
             if mdp.motion_limits is not None else None)
    if cfg.hard_velocity_limits and (ratio is None or ratio > 1):
        raise ValueError("Refined IK violates velocity bounds")
    if cfg.hard_joint_limits and (
        np.max(best - mdp.hard_hi[6:].cpu().numpy()) > 1e-6
        or np.max(mdp.hard_lo[6:].cpu().numpy() - best) > 1e-6
    ):
        raise ValueError("Refined IK violates joint bounds")
    np.savez_compressed(canonical / "reference.npz", **ref)
    contract.update(
        method=METHOD,
        source_reference_sha256=contract["reference_sha256"],
        reference_sha256=hashlib.sha256(
            (canonical / "reference.npz").read_bytes()
        ).hexdigest(),
        velocity_convention="forward_hand_preserve_object",
    )
    (canonical / "ik_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    control = json.loads((canonical / "control.json").read_text())
    control["default_q"] = (position_control_map(model) @ ref["qpos"][0, :n]).tolist()
    (canonical / "control.json").write_text(json.dumps(control, indent=2) + "\n")
    summary = dict(
        method=METHOD,
        device=str(device),
        reward_config=reward_config,
        refinement=options,
        steps=steps,
        frames=mdp.length,
        scale=mapped["scale"],
        root_translation_mean_mm=float(
            np.linalg.norm(mapped["root_translation"], axis=-1).mean() * 1000
        ),
        root_fit_rms_mm=float(np.sqrt(np.mean(mapped["root_fit_error"] ** 2)) * 1000),
        reference_velocity_max_ratio=ratio,
        final=history[-1],
        dynamic_execution_validated=False,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest = json.loads((canonical / "manifest.json").read_text())
    manifest.update(
        ik_method=METHOD,
        ik_summary=summary,
        pose_parameters_unchanged=False,
        reference_sha256=contract["reference_sha256"],
        note="Pen trajectory unchanged; fingertip-anchored root translation and temporal finger IK.",
    )
    (canonical / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return summary
