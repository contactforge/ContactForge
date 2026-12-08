from __future__ import annotations

import torch
from contactforge.tasks.contact.state import CONTACT_DIM


def _make_fields(
    num_joints: int,
    context_dim: int,
    num_actions: int | None = None,
    num_objects: int = 1,
    contact_dim: int = CONTACT_DIM,
    distance_dtype: str | None = None,
) -> dict[str, tuple[int | tuple[()], torch.dtype]]:
    state_dim = (13 + contact_dim) * num_objects + 2 * num_joints
    num_actions = num_joints if num_actions is None else num_actions
    fields = {
        "s": (state_dim, torch.float32),
        "s1": (state_dim, torch.float32),
        "a": (num_actions, torch.float32),
        "a_prev": (num_actions, torch.float32),
        "xi": (context_dim, torch.float32),
        "r": ((), torch.float32),
        "f": ((), torch.long),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
    }

    if distance_dtype is not None:
        width = contact_dim * num_objects
        for state, distance in (("s", "d"), ("s1", "d1")):
            fields[state] = (state_dim - width, torch.float32)
            fields[distance] = (width, getattr(torch, distance_dtype))
    return fields


def split_distances(transition, fields):
    if 'd' not in fields:
        return transition
    result = dict(transition)
    width = fields['s'][0]
    for state, distance in (('s', 'd'), ('s1', 'd1')):
        if state in result:
            result[state], result[distance] = (
                transition[state][..., :width],
                transition[state][..., width:],
            )
    return result


def join_distances(fields):
    for state, distance in (('s', 'd'), ('s1', 'd1')):
        if distance in fields:
            fields[state] = torch.cat((fields[state], fields.pop(distance)), -1)
    return fields


FIELDS = _make_fields(29, 33)


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str | torch.device,
        num_joints: int = 29,
        context_dim: int = 33,
        sample_device: str | torch.device | None = None,
        num_actions: int | None = None,
        num_objects: int = 1,
        pin_memory: bool | None = None,
        contact_dim: int = CONTACT_DIM,
        distance_dtype: str | None = None,
    ):
        self.T = T
        self.N = N
        self.device = torch.device(device)
        self.sample_device = self.device if sample_device is None else torch.device(sample_device)
        self.pinned = self.device.type == "cpu" and self.sample_device.type == "cuda"
        if pin_memory is not None:
            self.pinned = self.pinned and pin_memory
        self.pin_host = self.sample_device.type == 'cuda' and pin_memory is not False
        self.write_event = None
        self.fields = _make_fields(
            num_joints, context_dim, num_actions, num_objects, contact_dim, distance_dtype
        )
        self.data = {}
        for key, (shape, dtype) in self.fields.items():
            field_shape = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[key] = torch.zeros(
                field_shape, dtype=dtype, device=self.device, pin_memory=self.pinned
            )
        self.ptr = 0
        self.size = 0
        self.host_data = None
        self.dirty_rows = set()
        self.transfer_bytes = 0

    def to(self, device):
        device = torch.device(device)
        if device == self.device:
            return self
        self._ready()
        if device.type == 'cpu':
            if self.host_data is None:
                self.host_data = {
                    key: torch.empty_like(value, device='cpu', pin_memory=self.pin_host)
                    for key, value in self.data.items()
                }
                rows = list(range(self.T))
            else:
                rows = sorted(self.dirty_rows)
            spans = []
            for row in rows:
                if spans and spans[-1][1] == row:
                    spans[-1] = (spans[-1][0], row + 1)
                else:
                    spans.append((row, row + 1))
            for key, value in self.data.items():
                for start, stop in spans:
                    self.host_data[key][start:stop].copy_(
                        value[start:stop], non_blocking=self.pin_host
                    )
                    self.transfer_bytes += value[start:stop].numel() * value.element_size()
            if spans:
                torch.cuda.current_stream(self.device).synchronize()
            self.data = self.host_data
            self.dirty_rows.clear()
        elif self.device.type == 'cpu':
            self.host_data = {
                key: value if not self.pin_host or value.is_pinned() else value.pin_memory()
                for key, value in self.data.items()
            }
            data = {}
            for key, value in self.host_data.items():
                target = torch.empty_like(value, device=device)
                if self.size < self.T:
                    target.zero_()
                target[: self.size].copy_(value[: self.size], non_blocking=self.pin_host)
                self.transfer_bytes += value[: self.size].numel() * value.element_size()
                data[key] = target
            self.data = data
        else:
            self.data = {key: value.to(device) for key, value in self.data.items()}
        self.device = device
        self.pinned = device.type == 'cpu' and self.pin_host
        self.write_event = None
        return self

    def add(self, transition: dict[str, torch.Tensor]) -> None:
        transition = split_distances(transition, self.fields)
        for key in self.fields:
            self.data[key][self.ptr].copy_(transition[key], non_blocking=self.pinned)
        if self.device.type != 'cpu' and self.host_data is not None:
            self.dirty_rows.add(self.ptr)
        if self.pinned:
            if self.write_event is None:
                self.write_event = torch.cuda.Event()
            self.write_event.record(torch.cuda.current_stream(self.sample_device))
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr - self.size + age) % self.T

    def _ready(self):
        if self.write_event is not None:
            self.write_event.synchronize()

    def _sampled(self, fields):
        fields = join_distances(fields)
        if self.sample_device == self.device:
            return fields
        return {
            key: (value.pin_memory() if self.pinned else value).to(
                self.sample_device, non_blocking=self.pinned
            )
            for key, value in fields.items()
        }

    def sample_windows(self, B: int, k: int) -> dict[str, torch.Tensor]:
        if not 1 <= k <= self.size:
            raise ValueError(f"window length must be in [1, {self.size}], got {k}")
        self._ready()
        start = torch.randint(0, self.size - k + 1, (B,), device=self.sample_device).to(self.device)
        env = torch.randint(0, self.N, (B,), device=self.sample_device).to(self.device)
        ages = start.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        envs = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, envs] for key in ("s", "s1", "a", "xi", "f", "done")}
        if 'd' in self.data:
            out.update({key: self.data[key][rows, envs] for key in ('d', 'd1')})
        done = out["done"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(B, 1, device=self.device), 1 - done[:, :-1]), -1),
            -1,
        )
        out["mask"] = mask
        return self._sampled(out)

    def sample_starts(
        self,
        B: int,
        hist: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if hist < 1:
            raise ValueError(f"history length must be positive, got {hist}")
        self._ready()
        age = torch.randint(0, self.size, (B,), device=self.sample_device).to(self.device)
        env = torch.randint(0, self.N, (B,), device=self.sample_device).to(self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        history_rows = self._row(age.unsqueeze(-1) - back)
        history_envs = env.unsqueeze(-1).expand_as(history_rows)
        start = {key: self.data[key][row, env] for key in ("s", "a_prev", "xi", "f")}
        history = {
            key: self.data[key][history_rows, history_envs] for key in ("s", "a_prev", "xi", "f")
        }
        if 'd' in self.data:
            start['d'] = self.data['d'][row, env]
            history['d'] = self.data['d'][history_rows, history_envs]
        return self._sampled(start), self._sampled(history)


__all__ = ["FIELDS", "ReplayBuffer"]
