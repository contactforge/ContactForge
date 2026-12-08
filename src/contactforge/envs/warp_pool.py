import json

import torch


class WarpScenePool:
    state_fields = (
        'qpos',
        'qvel',
        'act',
        'time',
        'qacc_warmstart',
        'ctrl',
        'qfrc_applied',
        'xfrc_applied',
        'mocap_pos',
        'mocap_quat',
        'eq_active',
        'userdata',
    )

    def __init__(self):
        self.scenes = {}

    def key(self, env):
        return json.dumps(
            [env.mdp.physics_signature, env.num_envs, str(env.device)], sort_keys=True
        )

    def find(self, env):
        return self.scenes.get(self.key(env))

    def register(self, env):
        key = self.key(env)
        if key not in self.scenes:
            self.scenes[key] = dict(owner=env, active=None)
        env._pool_state = None

    def activate(self, env):
        scene = self.scenes[self.key(env)]
        previous = scene['active']
        if previous is env:
            return
        with env.warp_scope(), torch.cuda.stream(env.torch_stream):
            if previous is not None:
                if previous._pool_state is None:
                    previous._pool_state = {
                        key: env.wp.to_torch(getattr(env.warp_data, key)).clone()
                        for key in self.state_fields
                        if hasattr(getattr(env.warp_data, key, None), 'ptr')
                    }
                else:
                    for key, value in previous._pool_state.items():
                        value.copy_(env.wp.to_torch(getattr(env.warp_data, key)))
            if env._pool_state is not None:
                for key, value in env._pool_state.items():
                    env.wp.to_torch(getattr(env.warp_data, key)).copy_(value)
        scene['active'] = env
