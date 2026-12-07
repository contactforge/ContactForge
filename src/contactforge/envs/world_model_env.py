from __future__ import annotations

import torch
from contactforge.tasks.task_spec import State


class WorldModelEnv:
    def __init__(self, mdp, world_model, policy, cfg):
        self.mdp = mdp
        self.wm = world_model
        self.pi = policy
        self.cfg = cfg

    def reward_term(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        previous_state: State,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reward = self.mdp.reward(state, frames, action, previous_action)
        transition_reward = getattr(self.mdp, "transition_reward", None)
        if transition_reward is not None:
            reward = reward + transition_reward(state, previous_state, frames)
        return reward, self.mdp.soft_termination(state, frames)

    def critic_input(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        parts = (self.mdp.critic_features(state, frames, normalized_context), goal)
        curriculum = getattr(self.mdp, 'curriculum', None)
        if curriculum is not None:
            parts += (curriculum.condition(frames),)
        position = getattr(self.mdp, 'position_curriculum', None)
        if position is not None and position.condition_dim:
            parts += (position.condition(frames),)
        return torch.cat(parts, -1)
