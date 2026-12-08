import torch

from contactforge.utils.geometry import flatten_state


@torch.no_grad()
def reference_starts(learner, batch_size):
    mdp = learner.mdp
    if not hasattr(learner, '_policy_warmup_reference'):
        frames = torch.arange(len(mdp.qpos), device=learner.device)
        state = mdp.ref_state(frames)
        if getattr(mdp.cfg, 'wm_vertex_contact', False):
            distances = mdp.vertex_contact_query().distances(state, mdp.kin)
            state = (*state[:6], distances)
        target = mdp.qpos[frames, : mdp.num_joints] @ learner.env.control_map.T
        target = target.clamp(mdp.control.target_lower, mdp.control.target_upper)
        previous = (target - mdp.control.default_q) / mdp.control.action_scale
        context = torch.zeros(len(frames), mdp.context_dim, device=learner.device)
        observations = mdp.obs(state, previous, context, frames)
        valid = frames[mdp.valid_imagination_start(frames, learner.cfg.horizon)]
        learner._policy_warmup_reference = dict(
            s=flatten_state(state),
            a_prev=previous,
            xi=context,
            f=frames,
            obs=observations,
            valid=valid,
        )
    cache = learner._policy_warmup_reference
    valid = cache['valid']
    if not len(valid):
        raise ValueError('Reference is shorter than the policy imagination horizon')
    frames = valid[torch.randint(len(valid), (batch_size,), device=learner.device)]
    back = torch.arange(learner.history_steps - 1, -1, -1, device=learner.device)
    history_frames = (frames[:, None] - back[None]).clamp_min(0)
    history = mdp.add_noise(cache['obs'][history_frames])
    learner.buffer.last_policy_sources = dict(reference=batch_size, historical=0, latest=0)

    learner.pi.obs_norm.update(history[:, -1])
    learner.pi.goal_norm.update(mdp.goal(frames, learner.cfg.goal_frames))
    return ({key: cache[key][frames] for key in ('s', 'a_prev', 'xi', 'f')}, {'obs': history})
