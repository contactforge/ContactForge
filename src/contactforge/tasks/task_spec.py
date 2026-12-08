from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

State = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]

CONTACTFORGE_TRANSITION_KEY = "contactforge"
CONTACTFORGE_STATE_KEY = "contactforge_state"


@runtime_checkable
class ContactForgeMdpProtocol(Protocol):
    num_joints: int
    num_actions: int
    context_dim: int
    obs_dim: int
    goal_frame_dim: int
    max_step_reward: float

    def obs(
        self,
        state: State,
        previous_action: torch.Tensor,
        context: torch.Tensor,
        frames: torch.Tensor,
    ) -> torch.Tensor: ...

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor: ...

    def goal(self, frames: torch.Tensor, num_frames: int) -> torch.Tensor: ...

    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor: ...

    def soft_termination(self, state: State, frames: torch.Tensor) -> torch.Tensor: ...

    def critic_features(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
    ) -> torch.Tensor: ...

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor: ...

    def valid_imagination_start(self, frames: torch.Tensor, horizon: int) -> torch.Tensor: ...

    def advance_frames(self, frames: torch.Tensor) -> torch.Tensor: ...

    def to(self, device: str | torch.device) -> ContactForgeMdpProtocol:
        ...


@runtime_checkable
class SupportsContactForgeProtocol(Protocol):
    @property
    def contactforge_mdp(self) -> ContactForgeMdpProtocol: ...


def get_contactforge_mdp(env: Any) -> ContactForgeMdpProtocol:
    if not isinstance(env, SupportsContactForgeProtocol):
        raise TypeError(f"{type(env).__name__} does not provide the ContactForge MDP contract")
    return env.contactforge_mdp


__all__ = [
    "CONTACTFORGE_STATE_KEY",
    "CONTACTFORGE_TRANSITION_KEY",
    "State",
    "ContactForgeMdpProtocol",
    "SupportsContactForgeProtocol",
    "get_contactforge_mdp",
]
