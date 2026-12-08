from __future__ import annotations

import torch

from contactforge.utils.torch_ops import clip_grad_norm

KEYS = ('s', 'a', 'xi', 'f', 's1', 'mask')


def forward_backward(learner, window):
    if 'wm_context' in window:
        predicted = learner._wm_rollout_fn(
            window['s'], window['a'], window['wm_context'], contexts_ready=True
        )
    else:
        predicted = learner._wm_rollout_fn(window['s'], window['a'], window['xi'], window['f'])
    loss, last_error = learner._wm_err_fn(predicted, window['s1'], window['mask'])
    learner.backward(loss * 1.0, 'wm')
    total_loss = torch.zeros((), device=learner.device)
    total_error = torch.zeros_like(total_loss)
    total_loss += loss.detach() * 1.0
    total_error += (last_error.detach() * window['mask'][:, -1]).sum()
    denominator = window['mask'][:, -1].sum().clamp(min=1)
    return total_loss / learner.cfg.wm_window, total_error / denominator


def configure_optimizer(learner):
    optimizer = learner.opt_wm
    for group in optimizer.param_groups:
        group.update(
            lr=torch.as_tensor(group['lr'], device=learner.device).clone(),
            capturable=True,
            fused=True,
            foreach=False,
        )
        for parameter in group['params']:
            state = optimizer.state[parameter]
            if not state:
                state.update(
                    step=torch.zeros((), device=parameter.device),
                    exp_avg=torch.zeros_like(parameter),
                    exp_avg_sq=torch.zeros_like(parameter),
                )
            else:
                state['step'] = state['step'].to(parameter.device)
    optimizer.found_inf = torch.zeros((), device=learner.device)
    optimizer.grad_scale = None
    learner._wm_full_graph_skips = torch.zeros((), dtype=torch.int64, device=learner.device)


def optimizer_step(learner):
    norm = clip_grad_norm(learner.wm.parameters(), learner.cfg.grad_norm_clip)

    learner.opt_wm.found_inf.copy_(~torch.isfinite(norm))
    learner._wm_full_graph_skips.add_(learner.opt_wm.found_inf.to(torch.int64))
    learner.opt_wm.step()
    return norm


class FullWorldModelGraph:
    def __init__(self, learner, window):
        self.learner = learner
        keys = ('s', 'a', 'wm_context', 's1', 'mask') if 'wm_context' in window else KEYS
        self.inputs = {key: window[key].detach().clone() for key in keys}
        self.parameters = tuple(learner.wm.parameters())
        self.buffers = [
            (module, name, value)
            for module in learner.wm.modules()
            for name, value in module.named_buffers(recurse=False)
        ]
        for parameter in self.parameters:
            parameter.grad = torch.zeros_like(parameter)
        self.gradients = tuple(p.grad for p in self.parameters)
        tensors = [
            *self.parameters,
            *(value for _, _, value in self.buffers),
            learner._wm_full_graph_skips,
            learner.opt_wm.found_inf,
        ]
        tensors += [
            value
            for state in learner.opt_wm.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ]

        saved = [value.detach().clone() for value in tensors]
        stream = torch.cuda.Stream(device=learner.device)
        current = torch.cuda.current_stream(learner.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        current.wait_stream(stream)
        torch.cuda.synchronize(learner.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.step()
        with torch.no_grad():
            for destination, source in zip(tensors, saved):
                destination.copy_(source)
        self.replays = 0
        print(
            'Full WM CUDA Graph ready: forward, backward, float64 norm clipping, fused Adam',
            flush=True,
        )

    def step(self):
        self.learner.opt_wm.zero_grad(set_to_none=False)
        metrics = forward_backward(self.learner, self.inputs)
        optimizer_step(self.learner)
        return metrics

    def replay(self, window):
        for key, target in self.inputs.items():
            target.copy_(window[key])
        for module, name, captured in self.buffers:
            current = getattr(module, name)
            if current.data_ptr() != captured.data_ptr():
                captured.copy_(current)
        for parameter, gradient in zip(self.parameters, self.gradients):
            parameter.grad = gradient
        self.graph.replay()
        self.replays += 1
        self.learner.optimizer_attempts['wm'] += 1
        return tuple(value.detach().clone() for value in self.outputs)


def update(learner, window):
    if learner._wm_full_graph_runner is None:
        learner._wm_full_graph_runner = FullWorldModelGraph(learner, window)
    return learner._wm_full_graph_runner.replay(window)


def restore_optimizer_mode(learner, skipped=0):
    learner._wm_full_graph_runner = None
    if learner.cfg.wm_full_graph:
        configure_optimizer(learner)
        learner._wm_full_graph_skips.fill_(skipped)
    else:
        for group in learner.opt_wm.param_groups:
            group.update(capturable=False, fused=None, foreach=None)
        for state in learner.opt_wm.state.values():
            state['step'] = state['step'].cpu()
        for attribute in ('found_inf', 'grad_scale'):
            if hasattr(learner.opt_wm, attribute):
                delattr(learner.opt_wm, attribute)
