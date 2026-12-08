from contextlib import nullcontext

import torch
from torch.nn import functional as F
from torch.func import vmap

from contactforge import models


def linear(x, parameters, name):
    weight = parameters[name + '.weight']

    bias = parameters.get(name + '.bias')
    if bias is None:
        value = torch.bmm(x.flatten(1, -2), weight.transpose(1, 2))
    else:
        value = torch.baddbmm(bias[:, None], x.flatten(1, -2), weight.transpose(1, 2))
    return value.reshape(*x.shape[:-1], weight.shape[1])


def layer_norm(x, parameters, name):
    def apply(value, weight, bias):
        return F.layer_norm(value, (value.shape[-1],), weight, bias, 1e-5)

    return vmap(apply)(x, parameters[name + '.weight'], parameters[name + '.bias'])


def normalize(x, buffers, name, eps):
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],)
    return (x - buffers[name + '.mean'].view(shape)) / torch.sqrt(
        buffers[name + '.var'].view(shape) + eps**2
    )


def joint_ensemble(module, attention_fn):
    def call(parameters, buffers, obs_hist, goal):
        context = (
            torch.autocast(obs_hist.device.type, dtype=models.AMP_DTYPE)
            if models.AMP_DTYPE is not None and obs_hist.device.type in ('cuda', 'mps')
            else nullcontext()
        )
        with context:
            reference = linear(
                normalize(goal, buffers, 'goal_norm', module.goal_norm.eps).reshape(
                    *goal.shape[:2], module.goal_frames, -1
                ),
                parameters,
                'stem_r',
            )
            history = linear(
                normalize(obs_hist, buffers, 'obs_norm', module.obs_norm.eps), parameters, 'stem_h'
            )
            r, h = (
                layer_norm(reference, parameters, 'norm_r'),
                layer_norm(history, parameters, 'norm_h'),
            )
            rp, hp = r + buffers['position_r'], h + buffers['position_h']

            def split(value):
                return value.reshape(
                    *value.shape[:3], module.heads, module.dim // module.heads
                ).transpose(2, 3)

            q = split(
                torch.cat(
                    (
                        linear(rp, parameters, 'projections_r.0'),
                        linear(hp, parameters, 'projections_h.0'),
                    ),
                    2,
                )
            )
            k = split(
                torch.cat(
                    (
                        linear(rp, parameters, 'projections_r.1'),
                        linear(hp, parameters, 'projections_h.1'),
                    ),
                    2,
                )
            )
            v = split(
                torch.cat(
                    (
                        linear(r, parameters, 'projections_r.2'),
                        linear(h, parameters, 'projections_h.2'),
                    ),
                    2,
                )
            )
            attention = (
                attention_fn(q, k, v)
                .transpose(2, 3)
                .reshape(*goal.shape[:2], module.goal_frames + module.hist, module.dim)
            )
            reference = reference + linear(
                attention[:, :, : module.goal_frames], parameters, 'projections_r.3'
            )
            history = history + linear(
                attention[:, :, module.goal_frames :], parameters, 'projections_h.3'
            )

            def refine(value, name):
                normalized = layer_norm(value, parameters, name + '.norm')
                hidden = F.silu(linear(normalized, parameters, name + '.gate')) * linear(
                    normalized, parameters, name + '.value'
                )
                return value + linear(hidden, parameters, name + '.down')

            reference, history = refine(reference, 'refine_r'), refine(history, 'refine_h')
            value = torch.cat((history.flatten(2), reference.flatten(2)), -1)
            return linear(F.silu(linear(value, parameters, 'read')), parameters, 'action').float()

    return call
