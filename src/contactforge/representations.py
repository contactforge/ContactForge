import torch

from contactforge.tasks.task_spec import State
from contactforge.tasks.contact.state import CONTACT_DIM
from contactforge.utils.geometry import mat_to_6d, quat_to_mat


def from_mujoco(qpos: torch.Tensor, qvel: torch.Tensor, contact=None) -> State:
    n = qpos.shape[-1] - 7
    rotation = quat_to_mat(qpos[..., n + 3 : n + 7])
    return (
        qpos[..., n : n + 3],
        rotation,
        qvel[..., n : n + 3],
        (rotation @ qvel[..., n + 3 : n + 6, None]).squeeze(-1),
        qpos[..., :n],
        qvel[..., :n],
        qpos.new_zeros((*qpos.shape[:-1], CONTACT_DIM)) if contact is None else contact,
    )


def relative_state(state: State, origin: torch.Tensor) -> State:
    p, r, v, w, q, qd, contact = state
    return (p - origin, r, v, w, torch.cat((q[..., :3] - origin, q[..., 3:]), -1), qd, contact)


def features(state: State, include_contact: bool = True, spherical: bool = False) -> torch.Tensor:
    p, r, v, w, q, qd, contact = state
    if spherical:
        r = torch.eye(3, device=r.device, dtype=r.dtype).expand_as(r)
    parts = (p, mat_to_6d(r), v, w, q, qd)
    return torch.cat(parts + ((contact,) if include_contact else ()), -1)
