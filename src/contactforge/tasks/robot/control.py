import torch
from torch import nn


def policy_action_to_control(task, action, frames):
    action = action.clamp(-20, 20)
    to_world = getattr(task, 'policy_action_to_world', None)
    return to_world(action, frames) if to_world is not None else action


def checkpoint_action_reference(checkpoint):
    value = checkpoint.get('action_reference')
    if value is None:
        value = checkpoint.get('wm', {}).get('control.default_q')
    return value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value


class Control(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        for key in ("default_q", "action_scale", "target_lower", "target_upper"):
            self.register_buffer(key, torch.tensor(config[key], dtype=torch.float32))

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return (self.default_q + self.action_scale * action).clamp(
            self.target_lower, self.target_upper
        )

    def effective_action(self, action: torch.Tensor) -> torch.Tensor:
        return (self(action) - self.default_q) / self.action_scale
