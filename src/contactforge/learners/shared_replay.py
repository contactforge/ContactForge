import torch


@torch.no_grad()
def sample_balanced_windows(sequences, batch_size, window_length, *, include_frames=False):
    learners = tuple(sequences.values())
    count = len(learners)
    if hasattr(learners[0].buffer, 'pool'):
        allocation = torch.randint(count, (batch_size,)).bincount(minlength=count)
    else:
        base, extra = divmod(batch_size, count)
        allocation = torch.full((count,), base, dtype=torch.long)
        allocation[torch.randperm(count)[:extra]] += 1
    parts = []
    for index, (learner, size) in enumerate(zip(learners, allocation.tolist())):
        if not size:
            continue
        window = learner.buffer.sample_windows(size, window_length)
        from contactforge.tasks.contact.vertices import world_model_window

        window = world_model_window(learner.mdp, window)

        context = learner.mdp.world_model_context(window['xi'], window['f'])
        parts.append(
            dict(
                s=window['s'],
                s1=window['s1'],
                a=window['a'],
                mask=window['mask'],
                wm_context=context,
                sequence_index=torch.full((size,), index, device=window['s'].device),
                **({'f': window['f']} if include_frames else {}),
            )
        )
    return {key: torch.cat([part[key] for part in parts], 0) for key in parts[0]}
