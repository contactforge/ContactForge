from __future__ import annotations

from typing import cast
import torch
from contactforge.tasks.task_spec import State


def _set_requires_grad(module: torch.nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def policy_objective(learner, start, imagined):
    batch_size = len(start["f"])
    (
        initial_state,
        normalized_context,
        initial_goal,
        states,
        actions,
        previous_actions,
        all_frames,
        goals,
    ) = imagined
    state, frames, goal = states[-1], all_frames[-1], goals[-1]

    def flatten(parts: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(parts).flatten(0, 1)

    all_states = cast(
        State,
        tuple(flatten([item[index] for item in states]) for index in range(len(initial_state))),
    )
    previous_states = cast(
        State,
        tuple(
            flatten([initial_state[index]] + [item[index] for item in states[:-1]])
            for index in range(len(initial_state))
        ),
    )
    flat_frames = flatten(all_frames)
    rewards, dones = learner._reward_term_fn(
        all_states, flat_frames, flatten(actions), flatten(previous_actions), previous_states
    )
    rewards = rewards.view(learner.cfg.horizon, batch_size)
    dones = dones.view(learner.cfg.horizon, batch_size)
    alive = torch.cumprod(1 - dones, 0)
    continuation = torch.cat((torch.ones(1, batch_size, device=learner.device), alive[:-1]), 0)
    discount = learner.cfg.gamma ** torch.arange(
        learner.cfg.horizon, device=learner.device, dtype=torch.float32
    ).unsqueeze(-1)
    objective = (discount * continuation * rewards).sum(0)
    survival = alive[-1]
    upper = learner.mdp.reward_upper_bound(flat_frames).view_as(rewards) * learner.mdp.control_dt
    reward_sum = (continuation * rewards / upper).detach().sum(0)
    detached_rewards, detached_dones = rewards.detach(), dones.detach()
    if not learner.cfg.no_critic:
        objective = objective + (
            learner.cfg.gamma**learner.cfg.horizon
        ) * survival * learner.critic(
            learner._critic_input_fn(state, frames, normalized_context, goal)
        )
    loss = -objective.mean()
    critic_input = None
    if not learner.cfg.no_critic:
        with torch.no_grad():
            critic_states = cast(
                State,
                tuple(
                    torch.cat(
                        (
                            initial_state[index].unsqueeze(0),
                            torch.stack([item[index].detach() for item in states]),
                        ),
                        0,
                    ).flatten(0, 1)
                    for index in range(len(initial_state))
                ),
            )
            critic_frames = torch.cat(
                (start["f"].unsqueeze(0), torch.stack(all_frames)), 0
            ).flatten()
            critic_goals = torch.cat((initial_goal.unsqueeze(0), torch.stack(goals)), 0).flatten(
                0, 1
            )
            critic_context = (
                normalized_context.unsqueeze(0)
                .expand(learner.cfg.horizon + 1, -1, -1)
                .flatten(0, 1)
            )
            critic_input = learner._critic_input_fn(
                critic_states, critic_frames, critic_context, critic_goals
            ).view(learner.cfg.horizon + 1, batch_size, -1)
    return (
        loss,
        reward_sum / learner.cfg.horizon,
        survival.detach(),
        critic_input,
        detached_rewards,
        detached_dones,
    )


def _sample_valid_starts(
    learner, batch_size: int
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if getattr(learner, 'reference_policy_warmup', False):
        from contactforge.learners.reference_warmup import reference_starts

        return reference_starts(learner, batch_size)
    if hasattr(learner.buffer, 'pool'):
        from contactforge.learners.policy_starts import mixed_starts

        return mixed_starts(learner, batch_size)
    starts = []
    histories = []
    count = 0
    while count < batch_size:
        start, history = learner.buffer.sample_starts(2 * batch_size, learner.history_steps)
        valid = learner.mdp.valid_imagination_start(start["f"], learner.cfg.horizon)
        indices = valid.nonzero(as_tuple=False).squeeze(-1)[: batch_size - count]
        starts.append({key: value[indices] for key, value in start.items()})
        histories.append({key: value[indices] for key, value in history.items()})
        count += len(indices)

    def concatenate(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}

    return concatenate(starts), concatenate(histories)
