from pathlib import Path

import torch

from contactforge.runners.config import RunConfig
from contactforge.learners.sequence_learner import SequenceLearner
from contactforge.envs.motion_tracking_env import MotionTrackingEnv


def make_learner(plan, output, shared_learner=None, warp_pool=None):
    cfg = RunConfig(**plan["learner"])
    runtime = plan["runtime"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if runtime["device"] == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    action_reference = (
        plan.get('action_reference')
        if shared_learner is None
        else shared_learner.mdp.control.default_q.cpu().tolist()
    )
    if plan.get('checkpoint'):
        from contactforge.tasks.robot.control import checkpoint_action_reference

        action_reference = checkpoint_action_reference(
            torch.load(plan['checkpoint'], map_location='cpu', weights_only=True)
        )
    env = MotionTrackingEnv(
        plan["data_dir"],
        runtime["num_envs"],
        runtime["device"],
        runtime["backend"],
        gamma=cfg.gamma,
        goal_stride=cfg.goal_stride,
        from_start_fraction=cfg.from_start_fraction,
        reset_sampling_weights=cfg.reset_sampling_weights,
        reset_difficulty_temperature=cfg.reset_difficulty_temperature,
        reset_history_decay=cfg.reset_history_decay,
        start_frame=cfg.start_frame,
        max_episode_steps=cfg.max_episode_steps,
        nconmax=runtime["nconmax"],
        njmax=runtime["njmax"],
        nccdmax=runtime["nccdmax"],
        reward_cfg=cfg.reward_config(),
        action_reference=action_reference,
        evaluation_settings=plan.get("evaluation"),
        warp_pool=warp_pool,
        bound_ccd_workspace=cfg.bound_ccd_workspace,
        shared_warp_env=(
            shared_learner.env
            if shared_learner is not None and runtime['backend'] == 'warp'
            else None
        ),
    )
    if env.mdp.motion_limits is not None:
        if (cfg.hist - 1) * cfg.hist_stride + 1 < 2:
            raise ValueError("Motion limiting requires at least two consecutive observations")
    learner = SequenceLearner(
        env, cfg, output, backend=runtime["backend"], shared_learner=shared_learner
    )
    learner.saving = plan.get("saving", {}).get("training", {})
    if env.mdp.evaluation_state is not None:
        from contactforge.runners.training_evaluation import TrainingEvaluator

        learner.training_evaluator = TrainingEvaluator(plan, output)
    return learner
