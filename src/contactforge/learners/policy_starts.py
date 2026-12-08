import torch

from contactforge.utils.geometry import flatten_state, unflatten_state


def history_observations(learner, history):
    if 'obs' in history:
        return history['obs']
    with torch.no_grad():
        observations = learner.mdp.obs(
            unflatten_state(
                history['s'],
                getattr(learner.mdp, "num_objects", 1),
                getattr(learner.mdp, "state_contact_dim", 20),
            ),
            history['a_prev'],
            history['xi'],
            history['f'],
        )
    return learner.mdp.add_noise(observations)


def source_counts(batch, reference_fraction, latest_fraction):
    if not 0 <= reference_fraction <= 1 or not 0 <= latest_fraction <= 1 - reference_fraction:
        raise ValueError('Policy source fractions must sum to at most one')
    reference = round(batch * reference_fraction)
    latest = round(batch * latest_fraction)
    return reference, batch - reference - latest, latest


@torch.no_grad()
def mixed_starts(learner, batch):
    cfg, mdp, view = learner.cfg, learner.mdp, learner.buffer
    reference_count, historical_count, latest_count = source_counts(
        batch, cfg.policy_reference_fraction, cfg.policy_latest_fraction
    )
    starts, observations, sources = [], [], []
    info = learner._state_info()
    history_length = learner.history_steps

    def reference(count):
        frames = torch.zeros(count, device=learner.device, dtype=torch.long)
        state = mdp.ref_state(frames)
        if getattr(mdp.cfg, 'wm_vertex_contact', False):
            if not hasattr(learner, '_reference_start_distance'):
                learner._reference_start_distance = mdp.vertex_contact_query().distances(
                    tuple(value[:1] for value in state), mdp.kin
                )
            state = (*state[:6], learner._reference_start_distance.expand(count, -1))
        target = mdp.qpos[frames, : mdp.num_joints] @ learner.env.control_map.T
        target = target.clamp(mdp.control.target_lower, mdp.control.target_upper)
        previous = (target - mdp.control.default_q) / mdp.control.action_scale
        context = torch.zeros(count, mdp.context_dim, device=learner.device)
        start = dict(s=flatten_state(state), a_prev=previous, xi=context, f=frames)
        obs = mdp.add_noise(mdp.obs(state, previous, context, frames))
        return start, obs[:, None].expand(-1, history_length, -1)

    def latest(count):
        valid = mdp.valid_imagination_start(info['f'], cfg.horizon).nonzero().flatten()
        if not len(valid):
            return None
        ids = valid[torch.randint(len(valid), (count,), device=learner.device)]
        start = {k: info[k][ids] for k in ('s', 'a_prev', 'xi', 'f')}
        current = mdp.add_noise(
            mdp.obs(
                unflatten_state(
                    start['s'],
                    getattr(mdp, "num_objects", 1),
                    getattr(mdp, "state_contact_dim", 20),
                ),
                start['a_prev'],
                start['xi'],
                start['f'],
            )
        )

        history = torch.cat((learner.obs_hist[ids, 1:], current[:, None]), 1)
        history = torch.where(
            (info['ep_step'][ids] == 0)[:, None, None], current[:, None].expand_as(history), history
        )
        return start, history

    if reference_count:
        start, obs = reference(reference_count)
        starts.append(start)
        observations.append(obs)
        sources.extend([0] * reference_count)
    remaining = historical_count
    for _ in range(16):
        if not remaining:
            break
        try:
            start, history = view.sample_starts(max(2 * remaining, 32), history_length)
        except RuntimeError:
            break
        valid = mdp.valid_imagination_start(start['f'], cfg.horizon).nonzero().flatten()[:remaining]
        if len(valid):
            starts.append({k: x[valid] for k, x in start.items()})
            observations.append(
                history_observations(learner, {k: x[valid] for k, x in history.items()})
            )
            sources.extend([1] * len(valid))
            remaining -= len(valid)

    latest_count += remaining
    if latest_count:
        sampled = latest(latest_count)
        source = 2
        if sampled is None:
            sampled, source = reference(latest_count), 0
        start, obs = sampled
        starts.append(start)
        observations.append(obs)
        sources.extend([source] * latest_count)
    order = torch.randperm(batch, device=learner.device)
    source = torch.tensor(sources, device=learner.device)[order]
    view.last_policy_sources = dict(
        reference=sources.count(0), historical=sources.count(1), latest=sources.count(2)
    )
    view.last_policy_source_ids = source
    return (
        {k: torch.cat([s[k] for s in starts])[order] for k in starts[0]},
        {'obs': torch.cat(observations)[order]},
    )
