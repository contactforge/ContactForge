from __future__ import annotations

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
