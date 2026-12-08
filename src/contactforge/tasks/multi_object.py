import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from contactforge.data.motion_library import MotionLibrary, discover_motions, model_signature
from contactforge.tasks.single_object import SingleObjectTask
from contactforge.tasks.robot.scene import load_scene
from contactforge.utils.geometry import mat_to_quat


def object_state(state, index):
    p, r, v, w, q, qd, contact = state
    return (
        p[..., index, :],
        r[..., index, :, :],
        v[..., index, :],
        w[..., index, :],
        q,
        qd,
        contact[..., index * 20 : (index + 1) * 20],
    )


def combine_states(states):
    return (
        *[torch.stack([s[i] for s in states], -3 if i == 1 else -2) for i in range(4)],
        states[0][4],
        states[0][5],
        torch.cat([s[6] for s in states], -1),
    )


def state_qpos(state):
    p, r, _, _, q, _, _ = state
    objects = torch.cat((p, mat_to_quat(r)), -1)
    return torch.cat((q, objects.flatten(-2) if p.ndim == q.ndim + 1 else objects), -1)


def make_task(data_dir, *args, **kwargs):
    entries = data_dir if isinstance(data_dir, list) else discover_motions(data_dir)
    cls = MultiObjectTask if (Path(entries[0][1]) / 'objects.json').is_file() else SingleObjectTask
    return cls(data_dir, *args, **kwargs)


def object_errors(task, state, frames):
    if isinstance(task, MultiObjectTask):
        results = [
            object_errors(t, object_state(state, i), frames) for i, t in enumerate(task.objects)
        ]
        return tuple(torch.cat([r[j] for r in results], -1) for j in range(2))
    ref = task.ref_state(frames)
    return (
        (state[0] - ref[0]).norm(dim=-1, keepdim=True),
        task.symmetry.angle_degrees(state[1], ref[1])[..., None],
    )


class MultiObjectTask(SingleObjectTask):
    def __init__(
        self,
        data_dir,
        device='cpu',
        cfg=None,
        goal_stride=None,
        hand=None,
        action_reference=None,
        evaluation_settings=None,
    ):
        motions = MotionLibrary(data_dir, device)
        layouts = [json.loads((p / 'objects.json').read_text())['objects'] for p in motions.paths]
        names = [o['name'] for o in layouts[0]]
        if len(names) < 2 or any([o['name'] for o in layout] != names for layout in layouts):
            raise ValueError('Multi-object references must preserve the ordered object identities')
        objects = []
        for i in range(len(names)):
            entries = [
                (name, path / layout[i]['path'])
                for name, path, layout in zip(motions.names, motions.paths, layouts)
            ]
            objects.append(
                SingleObjectTask(
                    entries,
                    device,
                    copy.copy(cfg),
                    goal_stride,
                    hand,
                    action_reference,
                    evaluation_settings,
                )
            )

        self.__dict__.update(objects[0].__dict__)
        self.objects, self.object_names, self.num_objects = objects, names, len(objects)
        self.motions, self.data_dir = motions, motions.paths[0]
        self.qpos, self.qvel = motions.qpos, motions.qvel
        model = load_scene(
            self.data_dir / 'scene.xml', self.cfg.ignore_wrist_table_penetration, self.hand
        )
        self.hand.validate(model)
        self.physics_signature = model_signature(model)
        for path in motions.paths[1:]:
            other = load_scene(
                path / 'scene.xml', self.cfg.ignore_wrist_table_penetration, self.hand
            )
            if model_signature(other) != self.physics_signature:
                raise ValueError('Multi-object trajectories must share the same physical scene')
        n = self.num_joints
        for i, task in enumerate(objects):
            torch.testing.assert_close(task.qpos[..., :n], self.qpos[..., :n])
            torch.testing.assert_close(task.qvel[..., :n], self.qvel[..., :n])
            torch.testing.assert_close(
                task.qpos[..., n:], self.qpos[..., n + 7 * i : n + 7 * (i + 1)]
            )
            torch.testing.assert_close(
                task.qvel[..., n:], self.qvel[..., n + 6 * i : n + 6 * (i + 1)]
            )
            task.reference_origins = objects[0].reference_origins
            task.reference_rotations = objects[0].reference_rotations
            task.control = self.control
            task.evaluation_state = self.evaluation_state
            task.position_curriculum = self.position_curriculum
        self.reference = combine_states([t.reference for t in objects])
        self.reference_contact = self.reference[6]
        self.state_contact_labels = torch.cat([t.state_contact_labels for t in objects], -1)
        self.contact_labels = self.state_contact_labels
        self.obs_dim = sum(t.obs_dim - t.num_actions for t in objects) + self.num_actions
        self.goal_frame_dim = sum(t.goal_frame_dim for t in objects)
        self.obs_noise = torch.cat(
            (
                *[t.obs_noise[: -t.num_actions] for t in objects],
                objects[0].obs_noise[-self.num_actions :],
            )
        )
        contracts = [t.symmetry.contract for t in objects]
        definition = dict(
            objects=[
                dict(name=name, symmetry=t.symmetry.definition) for name, t in zip(names, objects)
            ]
        )
        self.symmetry = SimpleNamespace(
            contract=dict(objects=contracts),
            definition=definition,
            spherical=all(t.symmetry.spherical for t in objects),
            discrete_only=False,
            sha256=hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest(),
        )
        if self.cfg.physical_constraints:
            from contactforge.tasks.collision.mesh import PenCollision

            self.collision = PenCollision(
                model,
                device,
                self.cfg.collision_batch_size,
                self.cfg.ignore_wrist_table_penetration,
                self.hand,
            )

    def to(self, device):
        if torch.device(device) == self.device:
            return self
        task = MultiObjectTask(
            self.motions.directory,
            device,
            copy.copy(self.cfg),
            self.goal_stride,
            self.hand,
            self.control.default_q.cpu().tolist(),
            self.evaluation_state.settings if self.evaluation_state else None,
        )
        if self.evaluation_state:
            task.evaluation_state.load_state_dict(self.evaluation_state.state_dict())
        task.set_training_iteration(self.position_curriculum.iteration)
        return task

    def checkpoint_contract(self):
        return dict(
            task='multiple_rigid_objects_v1',
            object_names=self.object_names,
            objects=[t.checkpoint_contract() for t in self.objects],
            policy_contact=self.cfg.policy_contact,
            relative_reference=self.cfg.relative_reference,
            relative_pose=self.relative_pose,
            policy_spherical_invariant=self.cfg.policy_spherical_invariant,
        )

    def state_from_mujoco(self, qpos, qvel, frames):
        n = self.num_joints
        return combine_states(
            [
                task.state_from_mujoco(
                    torch.cat((qpos[..., :n], qpos[..., n + 7 * i : n + 7 * (i + 1)]), -1),
                    torch.cat((qvel[..., :n], qvel[..., n + 6 * i : n + 6 * (i + 1)]), -1),
                    frames,
                )
                for i, task in enumerate(self.objects)
            ]
        )

    def policy_features(self, state, frames):
        return torch.cat(
            [t.policy_features(object_state(state, i), frames) for i, t in enumerate(self.objects)],
            -1,
        )

    def goal(self, frames, num_frames):
        return torch.cat(
            [
                t.goal(frames, num_frames).reshape(*frames.shape, num_frames, -1)
                for t in self.objects
            ],
            -1,
        ).flatten(-2)

    def critic_features(self, state, frames, normalized_context):
        return torch.cat(
            [
                t.critic_features(object_state(state, i), frames, normalized_context)
                for i, t in enumerate(self.objects)
            ],
            -1,
        )

    def world_model_context(self, context, frames):
        return torch.cat([t.world_model_context(context, frames) for t in self.objects], -1)

    def make_world_model(self, hidden):
        return MultiObjectWorldModel(self.objects, hidden)

    def state_tracking_terms(self, state, frames, poses=None):
        terms = [
            t.state_tracking_terms(object_state(state, i), frames, poses)
            for i, t in enumerate(self.objects)
        ]

        return {key: sum(row[key] for row in terms) / self.num_objects for key in terms[0]}

    def transition_reward(self, state, previous_state, frames=None):
        return self.objects[0].transition_reward(
            object_state(state, 0), object_state(previous_state, 0), frames
        )

    def termination_errors(self, state, frames):
        pairs = [
            t.termination_errors(object_state(state, i), frames) for i, t in enumerate(self.objects)
        ]
        return torch.cat([v for v, _ in pairs], -1), torch.cat([b for _, b in pairs], -1)

    def termination(self, state, frames):
        errors, bounds = self.termination_errors(state, frames)
        return (errors > bounds).any(-1)

    def soft_termination(self, state, frames):
        errors, bounds = self.termination_errors(state, frames)
        fail = 1 - (
            1 - torch.sigmoid((errors / bounds - 1) / self.cfg.soft_termination_width)
        ).prod(-1)
        return torch.maximum(fail, (frames >= self.motions.frame_end[frames]).to(fail.dtype))


class MultiObjectWorldModel(nn.Module):
    def __init__(self, tasks, hidden):
        super().__init__()
        from contactforge.models import mlp, RunningNorm

        self.parts = nn.ModuleList([t.make_world_model(()) for t in tasks])
        context = torch.zeros(1, tasks[0].context_dim, device=tasks[0].device)
        frames = torch.zeros(1, dtype=torch.long, device=context.device)
        self.context_sizes = [t.world_model_context(context, frames).shape[-1] for t in tasks]
        self.num_objects, self.num_joints = len(tasks), tasks[0].num_joints
        self.contact_dim = 20 * self.num_objects
        self.in_dim = sum(p.in_dim for p in self.parts)
        self.out_dim = 12 * self.num_objects + 2 * self.num_joints + self.contact_dim
        for part in self.parts:
            del part.net, part.in_norm, part.out_norm
        self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim - self.contact_dim, eps=1e-4)

    def inputs(self, state, action, context):
        contexts = context.split(self.context_sizes, -1)
        return torch.cat(
            [
                p.inputs(object_state(state, i), action, c)
                for i, (p, c) in enumerate(zip(self.parts, contexts))
            ],
            -1,
        )

    def targets(self, state, next_state):
        terms = [
            p.targets(object_state(state, i), object_state(next_state, i))
            for i, p in enumerate(self.parts)
        ]
        return torch.cat((*[v[..., :12] for v in terms], terms[0][..., 12:]), -1)

    def state_error(self, predicted_state, state):
        return self.targets(state, predicted_state)

    def step(self, state, action, context, return_contact_logits=False):
        from contactforge.models import run_mlp

        prediction = run_mlp(self.net, self.in_norm(self.inputs(state, action, context)))
        logits = prediction[..., -self.contact_dim :]
        delta = prediction[..., : -self.contact_dim] * self.out_norm.std() + self.out_norm.mean
        contexts = context.split(self.context_sizes, -1)
        shared = delta[..., 12 * self.num_objects :]
        states = [
            p.integrate(
                object_state(state, i),
                torch.cat((delta[..., 12 * i : 12 * (i + 1)], shared), -1),
                logits[..., 20 * i : 20 * (i + 1)],
                c,
            )
            for i, (p, c) in enumerate(zip(self.parts, contexts))
        ]
        result = combine_states(states)
        return (result, logits) if return_contact_logits else result
