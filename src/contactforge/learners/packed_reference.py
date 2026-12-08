from copy import copy
from itertools import groupby
import json

import torch

from contactforge.tasks.single_object import SingleObjectTask


class PackedReference(SingleObjectTask):
    def __init__(self, tasks):
        self.__dict__.update(tasks[0].__dict__)
        self.motions = copy(tasks[0].motions)
        lengths = torch.tensor([task.length for task in tasks], device=self.device)
        self.offsets = lengths.cumsum(0) - lengths
        clip_offsets = [0]
        for task in tasks:
            clip_offsets.append(clip_offsets[-1] + task.motions.count)
        for name in ('qpos', 'qvel', 'lengths'):
            setattr(self.motions, name, torch.cat([getattr(task.motions, name) for task in tasks]))
        self.motions.starts = torch.cat(
            [task.motions.starts + offset for task, offset in zip(tasks, self.offsets)]
        )
        self.motions.ends = torch.cat(
            [task.motions.ends + offset for task, offset in zip(tasks, self.offsets)]
        )
        self.motions.frame_end = torch.cat(
            [task.motions.frame_end + offset for task, offset in zip(tasks, self.offsets)]
        )
        self.motions.frame_motion = torch.cat(
            [task.motions.frame_motion + offset for task, offset in zip(tasks, clip_offsets)]
        )
        self.motions.count = clip_offsets[-1]
        self.qpos, self.qvel = self.motions.qpos, self.motions.qvel
        self.length = len(self.qpos)
        self.reference = tuple(torch.cat([task.reference[i] for task in tasks]) for i in range(7))
        if self.cfg.wm_vertex_contact and self.cfg.contact_tracking:
            self.vertex_reference_contact = torch.cat(
                [task.vertex_reference_contact for task in tasks]
            )
        for name in (
            'contact_reference_offsets',
            'state_contact_labels',
            'reference_axis_signs',
            'wrist_p',
            'wrist_r',
            'reference_origins',
            'wrist_action_origins',
            'wrist_initial_angles',
            'reference_rotations',
        ):
            setattr(self, name, torch.cat([getattr(task, name) for task in tasks]))
        self.friction_conditions = torch.cat(
            [task.friction_condition.expand(task.motions.count, -1) for task in tasks]
        )
        if self.cfg.wm_object_conditioning:
            self.object_conditions = torch.cat(
                [task.object_condition.expand(task.motions.count, -1) for task in tasks]
            )

    def friction_features(self, frames):
        return self.friction_conditions[self.motions.motion_ids(frames)]

    def object_features(self, frames):
        return self.object_conditions[self.motions.motion_ids(frames)]


def reference_groups(learners):
    def key(item):
        index, learner = item
        task = learner.mdp
        if type(task) is not SingleObjectTask:
            return ('individual', index)

        constants = [
            task.floor_position,
            task.floor_normal,
            task.gravity,
            task.obs_noise,
            *task.control.buffers(),
        ]
        return (
            json.dumps(task.symmetry.contract, sort_keys=True),
            repr(task.cfg),
            task.goal_stride,
            tuple(tuple(value.flatten().cpu().tolist()) for value in constants),
        )

    groups = []
    for _, entries in groupby(enumerate(learners), key):
        entries = list(entries)
        indices, members = zip(*entries)
        tasks = [r.mdp for r in members]
        task = PackedReference(tasks) if len(tasks) > 1 else tasks[0]
        groups.append((slice(indices[0], indices[-1] + 1), task))
    return groups
