from contactforge.utils.geometry import unflatten_state


def evaluate(mdp, qpos, qvel, frames, action, previous_action, previous_flat):
    poses = None
    if getattr(mdp.cfg, 'wm_vertex_contact', False):
        poses = mdp.kin(qpos[..., :mdp.num_joints])
        physical = mdp.state_from_mujoco(qpos, qvel, frames, poses=poses)
    else:
        physical = mdp.state_from_mujoco(qpos, qvel, frames)
    previous = unflatten_state(previous_flat, getattr(mdp, "num_objects", 1), getattr(mdp, "state_contact_dim", 20))
    reward = (mdp.reward(physical, frames, action, previous_action, poses=poses)
              if poses is not None else mdp.reward(physical, frames, action, previous_action))
    reward = reward + mdp.transition_reward(physical, previous, frames)
    return physical, reward, mdp.termination(physical, frames), poses
