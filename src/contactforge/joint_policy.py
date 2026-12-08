"""Joint temporal attention policy adapted from MetaCircleAI's Adam speedrun."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from contactforge import models


def position(steps, dim):
    phase = steps.float()[:, None] / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)[None]


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x):
        z = self.norm(x)
        return x + self.down(F.silu(self.gate(z)) * self.value(z))


class JointPolicy(nn.Module):
    def __init__(
        self,
        obs_dim,
        goal_frame_dim,
        num_actions,
        hist=10,
        goal_frames=10,
        dim=192,
        heads=4,
        hidden=512,
    ):
        super().__init__()
        self.hist, self.goal_frames = hist, goal_frames
        self.dim, self.heads = dim, heads
        self.obs_norm = models.RunningNorm(obs_dim)
        self.goal_norm = models.RunningNorm(goal_frames * goal_frame_dim)
        self.stem_r = nn.Linear(goal_frame_dim, dim)
        self.stem_h = nn.Linear(obs_dim, dim)
        self.norm_r = nn.LayerNorm(dim, eps=1e-5)
        self.norm_h = nn.LayerNorm(dim, eps=1e-5)
        self.projections_r = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(4)])
        self.projections_h = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(4)])
        self.register_buffer(
            'position_r', position(torch.arange(1, goal_frames + 1), dim), persistent=False
        )
        self.register_buffer(
            'position_h', position(torch.arange(1 - hist, 1), dim), persistent=False
        )
        self.refine_r = SwiGLU(dim, hidden)
        self.refine_h = SwiGLU(dim, hidden)
        self.read = nn.Linear((hist + goal_frames) * dim, dim)
        self.action = nn.Linear(dim, num_actions)
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.zero_()

    def split(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.dim // self.heads).transpose(1, 2)

    def encode(self, obs_hist, goal):
        reference = self.stem_r(self.goal_norm(goal).reshape(goal.shape[0], self.goal_frames, -1))
        history = self.stem_h(self.obs_norm(obs_hist))
        r, h = self.norm_r(reference), self.norm_h(history)
        qr, kr, vr, _ = self.projections_r
        qh, kh, vh, _ = self.projections_h
        q = torch.cat((qr(r + self.position_r), qh(h + self.position_h)), 1)
        k = torch.cat((kr(r + self.position_r), kh(h + self.position_h)), 1)
        v = torch.cat((vr(r), vh(h)), 1)
        return reference, history, self.split(q), self.split(k), self.split(v)

    def decode(self, reference, history, attention):
        attention = attention.transpose(1, 2).reshape(
            reference.shape[0], self.goal_frames + self.hist, self.dim
        )
        reference = self.refine_r(
            reference + self.projections_r[3](attention[:, : self.goal_frames])
        )
        history = self.refine_h(history + self.projections_h[3](attention[:, self.goal_frames :]))
        readout = torch.cat((history.flatten(1), reference.flatten(1)), -1)
        return self.action(F.silu(self.read(readout)))

    def _forward(self, obs_hist, goal):
        reference, history, q, k, v = self.encode(obs_hist, goal)
        attention = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.decode(reference, history, attention)

    def forward(self, obs_hist, goal):
        context = (
            torch.autocast(obs_hist.device.type, dtype=models.AMP_DTYPE)
            if models.AMP_DTYPE is not None and obs_hist.device.type in ('cuda', 'mps')
            else nullcontext()
        )
        with context:
            return self._forward(obs_hist, goal).float()
