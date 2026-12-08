import torch
from contactforge.tasks.contact.vertices import world_model_state
from torch.nn import functional as F
from torch.func import functional_call, vmap
from torch.utils.checkpoint import checkpoint

from contactforge import models as networks
from contactforge.learners.policy_starts import history_observations
from contactforge.utils.torch_ops import clip_grad_norm
from contactforge.learners.policy_learner import (
    policy_objective,
    _sample_valid_starts,
    _set_requires_grad,
)
from contactforge.tasks.robot.control import policy_action_to_control
from contactforge.utils.geometry import unflatten_state


def module_state(modules, *, detach=False):
    parameters = [dict(module.named_parameters()) for module in modules]
    buffers = [dict(module.named_buffers()) for module in modules]
    params = {key: torch.stack([row[key] for row in parameters]) for key in parameters[0]}
    if detach:
        params = {key: value.detach() for key, value in params.items()}
    return params, {key: torch.stack([row[key] for row in buffers]) for key in buffers[0]}


def independent_attention(q, k, v):
    count, batch, heads, steps, dim = q.shape
    inputs = [x.permute(1, 0, 2, 3, 4).reshape(batch, count * heads, steps, dim) for x in (q, k, v)]
    result = F.scaled_dot_product_attention(*inputs, dropout_p=0.0)
    return result.reshape(batch, count, heads, steps, dim).permute(1, 0, 2, 3, 4)


def joint_ensemble(module):
    from contactforge.learners.batched_joint import joint_ensemble as batched

    return batched(module, independent_attention)


def ensemble(module):
    from contactforge.joint_policy import JointPolicy

    if isinstance(module, JointPolicy):
        return joint_ensemble(module)

    def call(parameters, buffers, *inputs):
        return functional_call(module, (parameters, buffers), inputs)

    return vmap(call)


def prepare_action(mdp, action, frame, history, previous, context, normalized):
    action = policy_action_to_control(mdp, action, frame)
    to_world = getattr(mdp, 'policy_action_to_world', None)
    if (
        getattr(mdp, 'limit_action', None) is not None
        and getattr(mdp, 'motion_limits', None) is not None
    ):
        previous_previous = history[:, -2, -mdp.num_actions :]
        if to_world is not None:
            previous_previous = to_world(previous_previous, frame)
        action = mdp.limit_action(action, previous, previous_previous)
    condition = getattr(mdp, 'world_model_context', None)
    return action, condition(context, frame) if condition else normalized


def observe(mdp, goal_frames, state, action, context, frame):
    advance = getattr(mdp, 'advance_frames', None)
    frame = advance(frame) if advance else frame + 1
    observation = mdp.add_noise(mdp.obs(state, action, context, frame))
    return observation, frame, mdp.goal(frame, goal_frames)


def optimizer_steps(learners, name):
    policy = name == 'pi'
    modules = [r.pi if policy else r.critic for r in learners]
    optimizers = [r.opt_pi if policy else r.opt_v for r in learners]
    if learners[0].device.type != 'cuda' or any(r.scalers[name].is_enabled() for r in learners):
        return [
            r.optimizer_step(name, optimizer, module, policy=policy)
            for r, optimizer, module in zip(learners, optimizers, modules)
        ]

    norms = [
        clip_grad_norm(module.parameters(), r.cfg.grad_norm_clip)
        for r, module in zip(learners, modules)
    ]
    if policy:
        for r, module in zip(learners, modules):
            torch.nn.utils.clip_grad_value_(module.parameters(), r.cfg.grad_value_clip)
    finite = torch.stack([torch.isfinite(norm) for norm in norms]).cpu().tolist()
    return [
        r.optimizer_step(name, optimizer, module, policy=policy, grad_norm=norm, finite=ok)
        for r, optimizer, module, norm, ok in zip(learners, optimizers, modules, norms, finite)
    ]


class PolicyGroup:
    def __init__(self, learners, kernels=None):
        self.learners = list(learners)
        self.owner = self.learners[0]
        self.cfg, self.wm = self.owner.cfg, self.owner.wm
        if any(r.cfg.pi_microbatch or r.cfg.critic_microbatch for r in learners):
            raise ValueError(
                'Grouped policies use full batches; set policy/critic microbatch to zero'
            )

        if kernels is None:
            kernels = {}
        if not kernels:
            enabled = self.cfg.compile and self.cfg.compile_policy is not False

            def compile(function, *, network=False):
                return self.owner._compile(
                    function, enabled=enabled, dynamic=False if network else None
                )

            kernels.update(
                policy=compile(ensemble(self.owner.pi), network=True),
                value=compile(ensemble(self.owner.critic), network=True),
                dynamics=compile(self.wm.step),
                prepare=compile(prepare_action),
                observe=compile(observe),
            )
        self.policy, self.value = kernels['policy'], kernels['value']
        self.dynamics = kernels['dynamics']
        self.prepare, self.observe = kernels['prepare'], kernels['observe']
        self.step = self._step
        self.reference_groups = None
        if self.cfg.batch_policy_references:
            from contactforge.learners.packed_reference import reference_groups

            self.reference_groups = reference_groups(self.learners)

    def _step(
        self, params, buffers, states, histories, frames, contexts, normalized, goals, previous
    ):
        inputs = (params, buffers, histories[:, :, :: self.cfg.hist_stride], goals)
        if self.cfg.checkpoint_policy_activations:
            actions = checkpoint(self.policy, *inputs, use_reentrant=False)
        else:
            actions = self.policy(*inputs)
        count, batch = actions.shape[:2]
        if self.reference_groups is None:
            applied, conditions = zip(
                *(
                    self.prepare(
                        learner.mdp,
                        actions[i],
                        frames[i],
                        histories[i],
                        previous[i],
                        contexts[i],
                        normalized[i],
                    )
                    for i, learner in enumerate(self.learners)
                )
            )
            actions, conditions = torch.stack(applied), torch.cat(conditions)
        else:
            applied, conditions = [], []
            for part, task in self.reference_groups:
                offsets = getattr(task, 'offsets', frames.new_zeros(1))[:, None]
                action, condition = self.prepare(
                    task,
                    actions[part].flatten(0, 1),
                    (frames[part] + offsets).flatten(),
                    histories[part].flatten(0, 1),
                    previous[part].flatten(0, 1),
                    contexts[part].flatten(0, 1),
                    normalized[part].flatten(0, 1),
                )
                applied.append(action.view(-1, batch, action.shape[-1]))
                conditions.append(condition)
            actions, conditions = torch.cat(applied), torch.cat(conditions)
        next_state = self.dynamics(
            tuple(s.flatten(0, 1) for s in states), actions.flatten(0, 1), conditions
        )
        next_state = tuple(s.reshape(count, batch, *s.shape[1:]) for s in next_state)
        if self.reference_groups is None:
            observations, next_frames, next_goals = zip(
                *(
                    self.observe(
                        learner.mdp,
                        self.cfg.goal_frames,
                        tuple(s[i] for s in next_state),
                        actions[i],
                        contexts[i],
                        frames[i],
                    )
                    for i, learner in enumerate(self.learners)
                )
            )
            observations, next_frames, next_goals = map(
                torch.stack, (observations, next_frames, next_goals)
            )
        else:
            observations, next_frames, next_goals = [], [], []
            for part, task in self.reference_groups:
                offsets = getattr(task, 'offsets', frames.new_zeros(1))[:, None]
                obs, frame, goal = self.observe(
                    task,
                    self.cfg.goal_frames,
                    tuple(s[part].flatten(0, 1) for s in next_state),
                    actions[part].flatten(0, 1),
                    contexts[part].flatten(0, 1),
                    (frames[part] + offsets).flatten(),
                )
                observations.append(obs.view(-1, batch, obs.shape[-1]))
                next_frames.append(frame.view(-1, batch) - offsets)
                next_goals.append(goal.view(-1, batch, goal.shape[-1]))
            observations, next_frames, next_goals = map(
                torch.cat, (observations, next_frames, next_goals)
            )
        histories = torch.cat((histories[:, :, 1:], observations.unsqueeze(2)), 2)
        return next_state, actions, histories, next_frames, next_goals

    def update(self):
        samples = [_sample_valid_starts(r, r.cfg.pi_batch) for r in self.learners]
        return self.update_samples(samples)

    def update_samples(self, samples):
        cfg = self.cfg
        states, histories, contexts, normalized, frames, goals = [], [], [], [], [], []
        for learner, (start, history) in zip(self.learners, samples):
            mdp = learner.mdp
            states.append(
                world_model_state(
                    mdp,
                    unflatten_state(
                        start['s'],
                        getattr(mdp, "num_objects", 1),
                        getattr(mdp, "state_contact_dim", 20),
                    ),
                )
            )
            histories.append(history_observations(learner, history))
            contexts.append(start['xi'])
            normalized.append(mdp.normalize_context(start['xi']))
            frames.append(start['f'])
            goals.append(mdp.goal(start['f'], cfg.goal_frames))
            learner.opt_pi.zero_grad(set_to_none=True)
            _set_requires_grad(learner.critic, False)
        _set_requires_grad(self.wm, False)
        initial_states, initial_goals = states, goals
        states = tuple(torch.stack([s[i] for s in states]) for i in range(len(states[0])))
        histories, contexts, normalized, frames, goals = map(
            torch.stack, (histories, contexts, normalized, frames, goals)
        )
        previous = torch.stack([start['a_prev'] for start, _ in samples])
        params, buffers = module_state([r.pi for r in self.learners])
        trajectories = [([], [], [], [], []) for _ in self.learners]
        cache_dtype = (
            networks.AMP_DTYPE
            if cfg.reuse_frozen_wm_weights and self.owner.device.type in ('cuda', 'mps')
            else None
        )
        try:
            with networks.frozen_linear_weights(self.wm.net, cache_dtype):
                for _ in range(cfg.horizon):
                    states, actions, histories, frames, goals = self.step(
                        params,
                        buffers,
                        states,
                        histories,
                        frames,
                        contexts,
                        normalized,
                        goals,
                        previous,
                    )
                    for i, (ss, aa, pp, ff, gg) in enumerate(trajectories):
                        ss.append(tuple(s[i] for s in states))
                        aa.append(actions[i])
                        pp.append(previous[i])
                        ff.append(frames[i])
                        gg.append(goals[i])
                    previous = actions
                results = []
                for i, (learner, (start, history)) in enumerate(zip(self.learners, samples)):
                    imagined = (
                        initial_states[i],
                        normalized[i],
                        initial_goals[i],
                        *trajectories[i],
                    )
                    results.append(policy_objective(learner, start, imagined))

                torch.stack(
                    [r.scalers['pi'].scale(result[0]) for r, result in zip(self.learners, results)]
                ).sum().backward()
        finally:
            _set_requires_grad(self.wm, True)
            for learner in self.learners:
                _set_requires_grad(learner.critic, True)
        norms = optimizer_steps(self.learners, 'pi')

        inputs = [result[3] for result in results]
        losses = [result[0].detach() for result in results]
        rewards = torch.stack([result[4] for result in results])
        dones = torch.stack([result[5] for result in results])
        metrics = [(result[1].mean(), result[2].mean()) for result in results]
        del results, trajectories, params, states, histories, previous, actions, goals
        values = (
            self.critic_update(torch.stack(inputs), rewards, dones)
            if not cfg.no_critic
            else rewards.new_zeros(len(self.learners))
        )
        return [
            (loss, value.detach(), reward, norm.detach(), survival)
            for loss, value, (reward, survival), norm in zip(losses, values, metrics, norms)
        ]

    def critic_update(self, inputs, rewards, dones):
        cfg = self.cfg
        valid = torch.cat(
            (torch.ones_like(dones[:, :1]), (dones[:, :-1] < 1).to(dones).cumprod(1)), 1
        )
        critics = [r.critic for r in self.learners]
        for i, critic in enumerate(critics):
            critic.norm.update_masked(inputs[i, :-1], valid[i])
        with torch.no_grad():
            params, buffers = module_state(critics, detach=True)
            values = self.value(params, buffers, inputs.flatten(1, 2)).reshape(*inputs.shape[:3])
            target, targets = values[:, -1], []
            for t in range(cfg.horizon - 1, -1, -1):
                target = rewards[:, t] + cfg.gamma * (1 - dones[:, t]) * (
                    (1 - cfg.lam) * values[:, t + 1] + cfg.lam * target
                )
                targets.append(target)
            targets = torch.stack(targets[::-1], 1).flatten(1, 2)
        inputs, weights = inputs[:, :-1].flatten(1, 2), valid.flatten(1, 2)
        size = inputs.shape[1]
        minibatches = cfg.critic_minibatches or 1
        rows = torch.arange(len(critics), device=inputs.device)[:, None]
        for _ in range(cfg.critic_epochs):
            permutation = torch.stack([torch.randperm(size, device=inputs.device) for _ in critics])
            for index in range(minibatches):
                ids = permutation[
                    :, index * size // minibatches : (index + 1) * size // minibatches
                ]
                for learner in self.learners:
                    learner.opt_v.zero_grad(set_to_none=True)
                params, buffers = module_state(critics)
                prediction = self.value(params, buffers, inputs[rows, ids])
                loss = ((prediction - targets[rows, ids]).square() * weights[rows, ids]).sum(
                    1
                ) / weights[rows, ids].sum(1).clamp_min(1)
                torch.stack(
                    [r.scalers['v'].scale(loss[i]) for i, r in enumerate(self.learners)]
                ).sum().backward()
                optimizer_steps(self.learners, 'v')
        return loss.detach()
