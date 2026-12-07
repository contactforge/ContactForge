import torch
from contactforge.utils.geometry import rot_angle_sq


def errors(task, state, frames):
    p, _, v, _, q, qd, _ = state
    pr, _, vr, _, qr, qdr, _ = task.ref_state(frames)
    axis, axis_vel = task.axis_state(state)
    axis_ref, axis_vel_ref = task.axis_state(task.ref_state(frames))
    sign = task.symmetry.sign(axis, axis_ref)
    axis_ref, axis_vel_ref = axis_ref * sign, axis_vel_ref * sign
    if task.cfg.wrist_velocity_tracking:
        wrist_p, wrist_r, wrist_v, wrist_w = task.kin(q, wrist_only=True, qd=qd)
    else:
        wrist_p, wrist_r = task.kin(q, wrist_only=True)
    frames = frames.clamp(0, task.length - 1)
    errors = {
        "wrist_pos": ((wrist_p - task.wrist_p[frames]) ** 2).sum(-1),
        "wrist_ori": rot_angle_sq(wrist_r, task.wrist_r[frames]),
        "finger_pos": ((q[..., 6:] - qr[..., 6:]) ** 2).mean(-1),
        "finger_vel": ((qd[..., 6:] - qdr[..., 6:]) ** 2).mean(-1),
        "pen_pos": ((p - pr) ** 2).sum(-1),
        "pen_axis": ((axis - axis_ref) ** 2).sum(-1),
        "pen_vel": ((v - vr) ** 2).sum(-1),
        "pen_axis_vel": ((axis_vel - axis_vel_ref) ** 2).sum(-1),
    }
    if task.symmetry.discrete_only:
        reference = task.ref_state(frames)
        aligned = task.symmetry.align_rotation(state[1], reference[1])
        errors['pen_axis'] = (state[1] - aligned).square().sum((-1, -2)) / 2
        errors['pen_axis_vel'] = (state[3] - reference[3]).square().sum(-1)
    if task.cfg.wrist_velocity_tracking:
        errors["wrist_linvel"] = ((wrist_v - task.wrist_v[frames]) ** 2).sum(-1)
        errors["wrist_angvel"] = ((wrist_w - task.wrist_w[frames]) ** 2).sum(-1)
    return errors


def tracking_terms(task, errors):
    scale = 2 / (task.cfg.hand_weight + task.cfg.pen_weight)
    terms = {}
    for name, value in errors.items():
        normalized_error = value / getattr(task.cfg, name + "_std") ** 2
        if ((name == "pen_pos" and task.cfg.pen_pos_kernel == "cauchy")
                or (name in ("wrist_pos", "wrist_ori") and task.cfg.wrist_tracking_kernel == "cauchy")):
            quality = 1 / (1 + normalized_error)
        else:
            quality = torch.exp(-normalized_error)
        weight = task.cfg.pen_weight if name.startswith("pen_") else task.cfg.hand_weight
        if name.startswith('pen_'):
            spherical = getattr(getattr(task, 'symmetry', None), 'spherical', False)
            position = (task.cfg.pen_spherical_position_fraction if spherical
                        else task.cfg.pen_position_fraction)
            if name == 'pen_pos':
                share = position
            elif spherical:
                share = 1 - position if name == 'pen_vel' else 0
            else:
                share = (1 - position) / 3

            weight *= 4 * share
        terms[name] = scale * weight * quality
    return terms


def action_rate_cost(task, action, previous_action, dt=None):
    dt = task.control_dt if dt is None else dt

    delta = action - previous_action
    if getattr(task, 'relative_pose', False):
        from contactforge.tasks.robot.pose import root_rotation, rotate
        from contactforge.utils.geometry import so3_log
        target, previous = task.control(action), task.control(previous_action)
        inverse = root_rotation(previous[..., 3:6]).transpose(-1, -2)
        root_delta = torch.cat((rotate(inverse, target[..., :3] - previous[..., :3]),
                                so3_log(inverse @ root_rotation(target[..., 3:6]))), -1)
        delta = torch.cat((root_delta / task.control.action_scale[:6], delta[..., 6:]), -1)
    delta = delta * (task.cfg.action_rate_reference_dt / dt)
    return delta.square().sum(-1)


def reward(task, state, frames, action, previous_action, poses=None):
    if poses is None and task.cfg.profile == "finger_geometry":
        poses = task.kin(state[4])
    tracking = sum(state_tracking_terms(task, state, frames, poses).values())
    rate = action_rate_cost(task, action, previous_action)
    limits = (torch.relu(state[4] - task.soft_hi) + torch.relu(task.soft_lo - state[4])).sum(-1)
    reward = tracking + task.cfg.w_action_rate * rate + task.cfg.w_joint_limit * limits
    if task.cfg.physical_constraints:
        reward = reward + sum(constraint_terms(task, state, poses).values())
    return reward * task.control_dt


def constraint_terms(task, state, poses=None):
    violation = torch.relu(state[4] - task.hard_hi) + torch.relu(task.hard_lo - state[4])
    terms = {
        "hard_joint_limit": task.cfg.w_hard_joint_limit
        * (violation / task.limit_scale).square().sum(-1)
    }

    return terms


def state_tracking_terms(task, state, frames, poses=None):
    terms = tracking_terms(task, errors(task, state, frames))
    terms["wrist_pos"] *= task.cfg.wrist_pos_multiplier
    if task.cfg.profile == "baseline":
        return curriculum_tracking(task, normalize_hand_terms(task, terms), frames)
    scale = 2 * task.cfg.hand_weight / (task.cfg.hand_weight + task.cfg.pen_weight)

    terms["wrist_pos"] *= 0.75
    terms["wrist_ori"] *= 0.75
    reference = task.ref_state(frames)
    for name, index, weight, std in (
        ("finger_pos", 4, 0.5, task.cfg.finger_pos_std),
        ("finger_vel", 5, task.cfg.w_finger_vel, task.cfg.finger_vel_std),
    ):
        error = (state[index] - reference[index]).square()
        per_finger = torch.stack([error[..., ids].mean(-1) for ids in task.finger_joint_ids], -1)
        terms[name] = scale * weight * (1 / (1 + per_finger / std**2)).mean(-1)
    geometry = task.finger_geometry_errors(state, frames, poses)
    terms["finger_links"] = (
        scale * 0.75 * (1 / (1 + geometry[..., :2] / task.cfg.finger_links_std**2)).mean((-1, -2))
    )
    terms["finger_tips"] = scale * (1 / (1 + geometry[..., 2] / task.cfg.finger_tips_std**2)).mean(
        -1
    )
    terms = normalize_hand_terms(task, terms)
    return curriculum_tracking(task, terms, frames)


def curriculum_tracking(task, terms, frames):
    if getattr(task, "curriculum", None) is not None:
        factor = 1 - task.curriculum.fractions(frames)
        terms = {name: value if (name.startswith(("pen_", "contact_"))
                                 and name != "contact_reference_penalty") else value * factor
                 for name, value in terms.items()}
    return terms


def bounded_contact_penalties(task, penalties):
    fraction = task.cfg.contact_penalty_cap_fraction
    if not fraction or not penalties:
        return penalties
    spherical = getattr(getattr(task, 'symmetry', None), 'spherical', False)
    position = (task.cfg.pen_spherical_position_fraction if spherical
                else task.cfg.pen_position_fraction)
    cap = fraction * 8 * task.cfg.pen_weight * position / (
        task.cfg.hand_weight + task.cfg.pen_weight)
    if cap == 0:
        return {name: value * 0 for name, value in penalties.items()}
    total = -sum(penalties.values())
    factor = cap / (cap + total)
    return {name: value * factor for name, value in penalties.items()}


def contact_reference_cost(task, state, frames):
    if task.cfg.wm_vertex_contact:
        from contactforge.tasks.contact.vertices import reference_cost
        return reference_cost(task, state, frames.clamp(0, task.length-1))
    target = task.ref_state(frames.clamp(0, task.length - 1))[6].detach()
    valid = task.region_contact_query().valid

    error = ((state[6][..., :target.shape[-1]] - target) / 2).square()
    return (error * valid).sum(-1) / valid.sum().clamp_min(1)


def contact_quality(task, state, frames, poses=None):
    return contact_components(task, state, frames, poses)[:3]


def contact_components(task, state, frames, poses=None):
    frames = frames.clamp(0, task.length - 1)
    if task.cfg.wm_vertex_contact:
        from contactforge.tasks.contact.vertices import contact_components as vertices
        return vertices(task, state, frames, poses)
    labels = task.contact_labels[frames]
    if task.cfg.contact_surface == "semantic20":
        gaps = task.contact.gaps(state, task.kin, labels, task.contact_targets(state, frames),
                                 cutoff=1000.0, poses=poses)
    else:
        gaps = task.contact.gaps(state, task.kin, labels)
    if task.cfg.signed_contact:
        if task.cfg.contact_all_regions:
            from contactforge.tasks.contact.object_field import region_scores
            query = task.region_contact_query()
            actual = query.distances(state, task.kin, poses)
            gate, unexpected, penetration = region_scores(actual, labels, query.valid,
                threshold=task.cfg.unexpected_contact_distance,
                tolerance=task.cfg.penetration_tolerance, scale=task.cfg.contact_penetration_scale)

            quality = gate / (1 + (gaps / task.cfg.contact_gap_std).square())
            score = (quality * labels).sum(-1) / labels.sum(-1).clamp_min(1)
            return labels, actual, score, unexpected, penetration
        from contactforge.tasks.contact.signed import contact_quality as signed_quality
        quality = signed_quality(gaps, task.cfg.contact_gap_std,
                                 task.cfg.penetration_tolerance, task.cfg.penetration_scale)
        score = (quality * labels).sum(-1) / labels.sum(-1).clamp_min(1)
        return labels, gaps, score, torch.zeros_like(score), torch.zeros_like(score)
    error = torch.relu(gaps - task.cfg.contact_gap_tolerance)
    quality = 1 / (1 + (error / task.cfg.contact_gap_std).square())
    score = (quality * labels).sum(-1) / labels.sum(-1).clamp_min(1)
    return labels, gaps, score, torch.zeros_like(score), torch.zeros_like(score)


def hand_tracking_budget(task):
    wrist_weight = 0.75 if task.cfg.profile == "finger_geometry" else 1.0
    budget = 4.0 + wrist_weight * (task.cfg.wrist_pos_multiplier - 1)
    if task.cfg.profile == "finger_geometry":
        budget += task.cfg.w_finger_vel - 0.25
    if task.cfg.wrist_velocity_tracking:
        budget += task.cfg.w_wrist_linvel + task.cfg.w_wrist_angvel
    return budget


def normalize_hand_terms(task, terms):
    budget = hand_tracking_budget(task)
    if task.cfg.wrist_velocity_tracking:
        terms["wrist_linvel"] *= task.cfg.w_wrist_linvel
        terms["wrist_angvel"] *= task.cfg.w_wrist_angvel
    if task.cfg.wrist_budget is None:
        return {name: value if name.startswith("pen_") else value * (4 / budget)
                for name, value in terms.items()}
    hand_budget = 8 * task.cfg.hand_weight / (task.cfg.hand_weight + task.cfg.pen_weight)
    wrist_weight = (.75 if task.cfg.profile == "finger_geometry" else 1.) * (task.cfg.wrist_pos_multiplier + 1)
    if task.cfg.wrist_velocity_tracking:
        wrist_weight += task.cfg.w_wrist_linvel + task.cfg.w_wrist_angvel
    scale = 2 * task.cfg.hand_weight / (task.cfg.hand_weight + task.cfg.pen_weight)
    factors = dict(wrist=task.cfg.wrist_budget / (scale * wrist_weight),
                   finger=(hand_budget - task.cfg.wrist_budget) / (scale * (budget - wrist_weight)))
    return {name: value if name.startswith("pen_") else value * factors[name.split('_')[0]]
            for name, value in terms.items()}
