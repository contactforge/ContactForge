import torch


def termination_errors(task, state, frames):
    errors = task.errors(state, frames)
    names = ("pen_pos",) if task.symmetry.spherical else ("pen_pos", "pen_axis")
    if not task.cfg.terminate_pen_only:
        names += ("wrist_pos", "wrist_ori")

    values = torch.stack([errors[name] for name in names], -1)
    thresholds = values.new_tensor([getattr(task.cfg, "term_" + name) ** 2 for name in names])
    if getattr(task, 'position_curriculum', None) is not None:
        thresholds = torch.cat(
            (task.position_curriculum.threshold.square().reshape(1), thresholds[1:])
        )
    return values, thresholds


def termination(task, state, frames):
    values, thresholds = termination_errors(task, state, frames)
    return (values > thresholds).any(-1)


def soft_termination(task, state, frames):
    values, thresholds = termination_errors(task, state, frames)
    return 1 - (
        1 - torch.sigmoid((values / thresholds - 1) / task.cfg.soft_termination_width)
    ).prod(-1)
