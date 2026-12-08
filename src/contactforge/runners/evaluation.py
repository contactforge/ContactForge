import json
import time
from pathlib import Path

import numpy as np
import torch

from contactforge.utils.geometry import unflatten_state
from contactforge import models as networks
from contactforge.tasks.task_spec import CONTACTFORGE_STATE_KEY, CONTACTFORGE_TRANSITION_KEY

from contactforge.runners.config import RunConfig, PEN_SUCCESS_DEFAULTS
from contactforge.runners.wm_checkpoint import SHARED_CHECKPOINT_FORMAT
from contactforge.envs.motion_tracking_env import MotionTrackingEnv
from contactforge.tasks.robot.control import checkpoint_action_reference, policy_action_to_control


@torch.no_grad()
def evaluate(
    plan,
    checkpoint_path,
    output,
    max_steps=None,
    failure_tail_seconds=None,
    start_seconds=None,
    score_rewards=True,
    progress_interval=0,
    *,
    checkpoint_data=None,
    session=None,
):
    from contactforge.tasks.multi_object import state_qpos, object_errors
    from copy import deepcopy

    started = time.perf_counter()
    plan = deepcopy(plan)
    checkpoint_label = (
        str(Path(checkpoint_path).resolve())
        if checkpoint_path is not None
        else f"in-memory iteration {checkpoint_data['iteration']}"
    )
    from contactforge.data.motion_library import discover_motions

    multi_clip = not (Path(plan['data_dir']) / 'reference.npz').is_file()
    entries = discover_motions(plan['data_dir'])
    count = len(entries)
    if multi_clip:
        canonical = {item['name']: item['canonical'] for item in plan.get('motions', [])}
        plan['motions'] = [
            dict(name=name, path=str(directory), canonical=canonical.get(name, str(directory)))
            for name, directory in entries
        ]
    runtime = plan["runtime"]
    checkpoint = (
        checkpoint_data
        if checkpoint_data is not None
        else torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    )
    if checkpoint.get('format') == SHARED_CHECKPOINT_FORMAT:
        from contactforge.runners.shared_wm_runner import evaluate_shared

        return evaluate_shared(
            plan,
            checkpoint,
            output,
            max_steps=max_steps,
            failure_tail_seconds=failure_tail_seconds,
            start_seconds=start_seconds,
            score_rewards=score_rewards,
            progress_interval=progress_interval,
        )

    cfg = RunConfig.from_checkpoint({**checkpoint.get('args', {}), **plan["learner"]})
    success_limits = PEN_SUCCESS_DEFAULTS | plan.get('success', {})
    networks.AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)

    signature = json.dumps(
        [
            str(plan['data_dir']),
            runtime,
            plan['learner'],
            plan.get('evaluation'),
            score_rewards,
            checkpoint_action_reference(checkpoint),
        ],
        sort_keys=True,
    )
    reused = session is not None and session.get('signature') == signature
    if reused:
        env, policy = session['env'], session['policy']
    else:
        env = MotionTrackingEnv(
            plan["data_dir"],
            count,
            runtime["device"],
            runtime["backend"],
            gamma=cfg.gamma,
            goal_stride=cfg.goal_stride,
            auto_reset=False,
            action_reference=checkpoint_action_reference(checkpoint),
            reward_cfg=cfg.reward_config(),
            evaluation_settings=plan.get("evaluation"),
            nconmax=runtime["nconmax"],
            njmax=runtime["njmax"],
            nccdmax=runtime["nccdmax"],
        )
    mdp = env.mdp
    mdp.set_training_iteration(checkpoint['iteration'])
    if success_limits['position_from_termination']:
        success_limits['pen_position_m'] = float(mdp.position_curriculum.threshold)
    mdp.validate_checkpoint(checkpoint)
    if start_seconds is None:
        start_seconds = cfg.start_frame / mdp.frequency
    if not np.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start_seconds must be finite and nonnegative")
    start_frame = round(start_seconds * mdp.frequency)
    lengths = mdp.motions.lengths.cpu().numpy()
    if not np.all((0 <= start_frame) & (start_frame < lengths - 1)):
        raise ValueError("Start frame must precede the reference end")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not score_rewards:
        mdp.reward = lambda *args, **kwargs: torch.zeros(count, device=env.device)
        mdp.transition_reward = lambda *args, **kwargs: torch.zeros(count, device=env.device)
    if not reused:
        policy = networks.make_policy(mdp, cfg).to(env.device)
        networks.configure_normalization(policy, cfg.norm_eps, cfg.norm_max_count)
        if session is not None:
            session.update(signature=signature, env=env, policy=policy)
    policy.load_state_dict(checkpoint["pi"])
    policy.eval()
    initialized = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    destinations = (
        [output / f'motion_{index:04d}' for index in range(count)] if multi_clip else [output]
    )
    remaining = lengths - 1 - start_frame
    limits = remaining if max_steps is None else np.minimum(remaining, max_steps)
    stop_steps = torch.as_tensor(limits, device=env.device).clone()
    starts = mdp.motions.starts + start_frame
    finite = torch.ones(count, dtype=torch.bool, device=env.device)
    first_failure = torch.zeros(count, dtype=torch.long, device=env.device)
    history_steps = (cfg.hist - 1) * cfg.hist_stride + 1
    history, failures = None, []
    object_position_errors, object_rotation_errors = [], []
    env.control_step = 0
    env.reset(frames=starts)
    for frame in range(int(limits.max())):
        active = frame < stop_steps
        info = env.state.info[CONTACTFORGE_STATE_KEY]
        state = unflatten_state(
            info['s'], getattr(mdp, "num_objects", 1), getattr(mdp, "state_contact_dim", 20)
        )
        obs = mdp.obs(state, info['a_prev'], info['xi'], info['f'])
        history = (
            obs[:, None].expand(-1, history_steps, -1)
            if history is None
            else torch.cat((history[:, 1:], obs[:, None]), 1)
        )
        action = policy(history[:, :: cfg.hist_stride], mdp.goal(info['f'], cfg.goal_frames))
        action = policy_action_to_control(mdp, action, info['f'])
        result = env.step(action)
        state = unflatten_state(
            result.info[CONTACTFORGE_TRANSITION_KEY]['s1'],
            getattr(mdp, "num_objects", 1),
            getattr(mdp, "state_contact_dim", 20),
        )
        qpos = state_qpos(state)
        finite &= ~active | torch.isfinite(qpos).all(-1)
        position_errors, rotation_errors = object_errors(
            mdp, state, result.info[CONTACTFORGE_STATE_KEY]['f']
        )
        object_position_errors.append(position_errors)
        object_rotation_errors.append(rotation_errors)
        position_error, rotation_error = position_errors.amax(-1), rotation_errors.amax(-1)
        failed = (
            (position_error > success_limits['pen_position_m'])
            | (rotation_error > success_limits['pen_rotation_deg'])
        ) & active
        failures.append(failed)
        first_failure = torch.where((first_failure == 0) & failed, frame + 1, first_failure)
        if progress_interval and (frame + 1) % progress_interval == 0:
            print(
                f'EVAL environments={count} elapsed={(frame + 1) / mdp.frequency:.3f}s '
                f'reference={(start_frame + frame + 1) / mdp.frequency:.3f}s',
                flush=True,
            )
        if failure_tail_seconds is not None:
            tail_end = torch.maximum(
                first_failure, first_failure + round(failure_tail_seconds * mdp.frequency)
            )
            stop_steps = torch.where(
                first_failure > 0, torch.minimum(stop_steps, tail_end), stop_steps
            )
            if bool((frame + 1 >= stop_steps).all()):
                break
    steps_per_clip = stop_steps.cpu().tolist()
    if not bool(finite.all()):
        raise ValueError('Non-finite rollout cannot be accepted')

    failures = torch.stack(failures).cpu().numpy()
    object_position_errors = torch.stack(object_position_errors).cpu().numpy()
    object_rotation_errors = torch.stack(object_rotation_errors).cpu().numpy()
    rolled_out = time.perf_counter()
    reports = {}
    for index, ((name, _), destination, steps) in enumerate(
        zip(entries, destinations, steps_per_clip)
    ):
        destination.mkdir(parents=True, exist_ok=True)
        failed = failures[:steps, index]
        first = next((i + 1 for i, value in enumerate(failed) if value), None)
        report = dict(
            checkpoint=checkpoint_label,
            hand=mdp.hand.values['name'],
            steps=steps,
            num_objects=getattr(mdp, 'num_objects', 1),
            object_names=getattr(mdp, 'object_names', ['object']),
            seconds=steps / mdp.frequency,
            reference_seconds=int(lengths[index] - 1) / mdp.frequency,
            failure_tail_seconds=failure_tail_seconds,
            first_failure_seconds=first / mdp.frequency if first is not None else None,
            start_frame=start_frame,
            start_seconds=start_frame / mdp.frequency,
            remaining_reference_seconds=int(remaining[index]) / mdp.frequency,
            end_reference_seconds=(start_frame + steps) / mdp.frequency,
            first_failure_reference_seconds=(start_frame + first) / mdp.frequency
            if first is not None
            else None,
            reached_reference_end=bool(steps == remaining[index]),
            success=bool(start_frame == 0 and first is None and steps == remaining[index]),
            success_thresholds=success_limits,
            max_object_position_error_m=object_position_errors[:steps, index].max(0).tolist(),
            max_object_rotation_error_deg=object_rotation_errors[:steps, index].max(0).tolist(),
            position_failure_threshold_m=float(mdp.position_curriculum.threshold),
            reset_count=0,
            cuda_graph_enabled=env.use_cuda_graph,
            torque_limits=env.torque_limits,
            continued_after_failure=True,
            task_contract=mdp.checkpoint_contract(),
            symmetry=mdp.symmetry.definition,
            symmetry_sha256=mdp.symmetry.sha256,
            reward_scoring_enabled=score_rewards,
            parallel_environments=count,
        )
        (destination / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
        reports[name] = report
    if not multi_clip:
        report['timing'] = dict(
            environment_reused=reused,
            setup_seconds=initialized - started,
            rollout_seconds=rolled_out - initialized,
            total_seconds=time.perf_counter() - started,
        )
        (output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    report = dict(
        checkpoint=checkpoint_label,
        trajectories=count,
        success_rate=sum(item['success'] for item in reports.values()) / count,
        steps=sum(item['steps'] for item in reports.values()),
        motions=reports,
        parallel_environments=count,
    )
    report['timing'] = dict(
        environment_reused=reused,
        setup_seconds=initialized - started,
        rollout_seconds=rolled_out - initialized,
        total_seconds=time.perf_counter() - started,
    )
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
