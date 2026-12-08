from __future__ import annotations

import torch
from contactforge.tasks.task_spec import State
from contactforge.utils.geometry import unflatten_state


def update(learner, window=None) -> tuple[torch.Tensor, torch.Tensor]:
    if window is None:
        window = learner.buffer.sample_windows(learner.cfg.wm_batch, learner.cfg.wm_window)
    from contactforge.tasks.contact.vertices import world_model_window

    window = world_model_window(learner.mdp, window)
    if learner.cfg.wm_full_graph:
        from contactforge.learners.full_wm_graph import update

        return update(learner, window)
    batch_size = len(window['s'])
    chunk_size = learner.cfg.wm_microbatch or batch_size
    total_loss = torch.zeros((), device=learner.device)
    total_error = torch.zeros_like(total_loss)
    learner.opt_wm.zero_grad(set_to_none=True)
    for offset in range(0, batch_size, chunk_size):
        chunk = {key: value[offset : offset + chunk_size] for key, value in window.items()}
        if 'wm_context' in chunk:
            predicted = learner._wm_rollout_fn(
                chunk['s'], chunk['a'], chunk['wm_context'], contexts_ready=True
            )
        else:
            predicted = learner._wm_rollout_fn(chunk['s'], chunk['a'], chunk['xi'], chunk['f'])
        loss, last_error = learner._wm_err_fn(predicted, chunk["s1"], chunk["mask"])
        weight = len(chunk["s"]) / batch_size
        learner.backward(loss * weight, "wm")
        total_loss += loss.detach() * weight
        total_error += (last_error.detach() * chunk["mask"][:, -1]).sum()
    learner.optimizer_step("wm", learner.opt_wm, learner.wm)
    denominator = window["mask"][:, -1].sum().clamp(min=1)
    return total_loss / learner.cfg.wm_window, total_error / denominator


def rollout(
    learner,
    states: torch.Tensor,
    actions: torch.Tensor,
    contexts: torch.Tensor,
    frames: torch.Tensor | None = None,
    *,
    contexts_ready=False,
) -> tuple[State, torch.Tensor]:
    state = unflatten_state(
        states[:, 0], getattr(learner.mdp, "num_objects", 1), getattr(learner.wm, "contact_dim", 20)
    )
    predictions, contact_logits = [], []
    condition = getattr(learner.mdp, 'world_model_context', None)
    if not contexts_ready:
        contexts = (
            condition(contexts, frames)
            if condition is not None
            else learner.mdp.normalize_context(contexts)
        )
    step = getattr(learner, '_wm_step_fn', learner.wm.step)
    for index in range(learner.cfg.wm_window):
        state, logits = step(
            state,
            actions[:, index],
            contexts[:, index],
            return_contact_logits=True,
        )
        predictions.append(state)
        contact_logits.append(logits)
    return (
        tuple(
            torch.stack([prediction[i] for prediction in predictions], 1) for i in range(len(state))
        ),
        torch.stack(contact_logits, 1),
    )


def compute_loss(
    learner, predicted: tuple[State, torch.Tensor], next_states: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    states, contact_logits = predicted
    target = unflatten_state(
        next_states, getattr(learner.mdp, "num_objects", 1), getattr(learner.wm, "contact_dim", 20)
    )
    std = torch.maximum(learner.wm.out_norm.std(), learner.err_floor)
    error = (learner.wm.state_error(states, target) / std).square().mean(-1)
    if getattr(learner.wm, 'distance_contact', False):
        scale = learner.wm.distance_scale_m
        contact_error = torch.nn.functional.smooth_l1_loss(
            contact_logits / scale, target[6] / scale, reduction='none', beta=0.1
        ).mean(-1)
    elif getattr(learner.wm, 'signed_contact', False):
        contact_error = torch.nn.functional.smooth_l1_loss(
            contact_logits, target[6], reduction='none', beta=0.1
        )
        contact_error = contact_error.mean(-1)
    else:
        contact_error = torch.nn.functional.binary_cross_entropy_with_logits(
            contact_logits, target[6], reduction='none'
        ).mean(-1)
    error = error + learner.cfg.wm_contact_weight * contact_error
    return (error * mask).sum() / next_states.shape[0], error[:, -1]
