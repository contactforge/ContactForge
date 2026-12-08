from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from contactforge.utils.torch_ops import geometry_matmul

from contactforge.utils.geometry import mat_to_6d, quat_to_mat, so3_exp, so3_log
from contactforge.tasks.robot.pose import pose_state, root_rotation, root_angles, rotate
from contactforge.data.motion_library import MotionLibrary, model_signature, same_surfaces

from contactforge.tasks.robot.kinematics import HandKinematics
from contactforge.tasks.robot.hand import HandConfig, position_control_map
from contactforge.tasks.robot.motion_limits import HandMotionLimits
from contactforge.models import PenWorldModel
from contactforge.representations import features, from_mujoco, relative_state
from contactforge.tasks.robot.scene import load_scene

from contactforge.tasks.env_cfgs import RewardCfg
from contactforge.tasks.robot.control import Control, checkpoint_action_reference
from contactforge.tasks import rewards, termination
from contactforge.tasks.symmetry import AxialSymmetry

from contactforge.tasks.contact.state import CONTACT_DIM, NAMES, STATE_VERSION, contact_strength

CONTROL_DT = 1 / 400


def without_legacy_critic_conditioning(contract):
    result = {key: value for key, value in contract.items() if key != 'curriculum_conditioning'}
    if 'objects' in result:
        result['objects'] = [without_legacy_critic_conditioning(item) for item in result['objects']]
    return result


class SingleObjectTask:
    context_dim = 1
    max_step_reward = 8 * CONTROL_DT

    def __init__(
        self,
        data_dir: str | Path,
        device="cpu",
        cfg: RewardCfg | None = None,
        goal_stride=None,
        hand=None,
        action_reference=None,
        evaluation_settings=None,
    ):
        self.motions = MotionLibrary(data_dir, device)
        self.data_dir = self.motions.paths[0]
        self.device = torch.device(device)
        self.cfg = cfg or RewardCfg()
        from contactforge.tasks.position_curriculum import PositionErrorCurriculum

        self.position_curriculum = PositionErrorCurriculum(
            self.cfg.position_error_curriculum, self.cfg.term_pen_pos, device
        )
        self.relative_pose = self.cfg.relative_reference and self.cfg.relative_pose
        from contactforge.tasks.evaluation_state import DEFAULTS, SuccessTracker

        self.evaluation_state = (
            SuccessTracker(self.motions, evaluation_settings)
            if evaluation_settings is not None
            and evaluation_settings.get('eval_every', DEFAULTS['eval_every'])
            else None
        )
        hand_budget = 8 * self.cfg.hand_weight / (self.cfg.hand_weight + self.cfg.pen_weight)
        if self.cfg.wrist_budget is not None and not 0 < self.cfg.wrist_budget < hand_budget:
            raise ValueError('wrist_budget must be between zero and the total hand reward budget')
        if self.cfg.hard_velocity_limits and not self.cfg.hand_motion_limits:
            raise ValueError("hard_velocity_limits requires hand_motion_limits")
        self.symmetry = AxialSymmetry(self.data_dir / "symmetries.json", device)
        if self.cfg.profile not in ("baseline", "finger_geometry"):
            raise ValueError(self.cfg.profile)
        self.hand = hand or HandConfig.from_data(self.data_dir)
        model = load_scene(
            self.data_dir / "scene.xml",
            self.cfg.ignore_wrist_table_penetration,
            self.hand,
            self.cfg.collision_mesh_profile,
        )
        self.num_joints, self.finger_joint_ids = self.hand.validate(model)
        self.num_actions = model.nu
        policy_contact_dim = CONTACT_DIM if self.cfg.policy_contact else 0
        self.obs_dim = 15 + 2 * self.num_joints + self.num_actions + policy_contact_dim
        physical_dim = 7 if self.relative_pose else int(self.cfg.relative_reference)
        self.obs_dim += physical_dim
        floor = model.geom('floor')
        self.floor_position = torch.tensor(floor.pos.copy(), device=device, dtype=torch.float32)
        self.floor_normal = quat_to_mat(
            torch.tensor(floor.quat.copy(), device=device, dtype=torch.float32)
        )[..., :, 2]
        self.gravity = torch.tensor(model.opt.gravity.copy(), device=device, dtype=torch.float32)
        self.goal_frame_dim = 21 + 2 * self.num_joints + policy_contact_dim
        if self.symmetry.discrete_only:
            self.goal_frame_dim += 9
        self.kin = HandKinematics(model, self.hand).to(device)
        from contactforge.tasks.robot.joint_limits import apply_model_position_limits

        control = json.loads((self.data_dir / "control.json").read_text())
        apply_model_position_limits(model, self.hand.values["name"], control)
        self.physics_signature = model_signature(model, bool(self.cfg.collision_mesh_profile))
        from contactforge.tasks.object_condition import friction_condition

        self.friction_condition = friction_condition(model, device)
        if self.cfg.wm_object_conditioning:
            from contactforge.tasks.object_condition import object_condition

            self.object_condition = (
                object_condition(model, device)
                if self.cfg.wm_object_descriptor
                else torch.empty(0, device=device)
            )
        for directory in self.motions.paths[1:]:
            other_hand = HandConfig.from_data(directory)
            other_model = load_scene(
                directory / 'scene.xml',
                self.cfg.ignore_wrist_table_penetration,
                other_hand,
                self.cfg.collision_mesh_profile,
            )
            other_control = json.loads((directory / 'control.json').read_text())
            apply_model_position_limits(other_model, other_hand.values['name'], other_control)
            if (
                other_hand.values['name'] != self.hand.values['name']
                or model_signature(other_model, bool(self.cfg.collision_mesh_profile))
                != self.physics_signature
                or AxialSymmetry(directory / 'symmetries.json', device).contract
                != self.symmetry.contract
                or not same_surfaces(self.data_dir, directory)
            ):
                raise ValueError(
                    f'Trajectories must share the same hand, object, scene and contact regions: {directory}'
                )
            for key in ('action_scale', 'target_lower', 'target_upper'):
                if not np.array_equal(control[key], other_control[key]):
                    raise ValueError(f'Trajectories have different control.{key}: {directory}')

        if self.motions.count > 1:
            control['default_q'] = np.clip(
                position_control_map(model) @ model.qpos0[: self.num_joints],
                control['target_lower'],
                control['target_upper'],
            ).tolist()
        if action_reference is not None:
            control['default_q'] = action_reference
        elif self.cfg.relative_reference:
            control['default_q'][:3] = [0.0, 0.0, 0.0]
        self.control = Control(control).to(device)
        assert len(self.control.default_q) == self.num_actions
        self.frequency = self.motions.frequency
        self.control_dt = 1 / self.frequency
        self.max_step_reward = 8 * self.control_dt
        self.goal_stride = int(round(self.frequency / 50)) if goal_stride is None else goal_stride
        self.qpos, self.qvel = self.motions.qpos, self.motions.qvel
        self.motion_limits = None
        if self.cfg.hand_motion_limits:
            specification = self.hand.values['limits']
            self.motion_limits = HandMotionLimits(
                model,
                self.cfg,
                self.control_dt,
                specification=specification,
                control_map=position_control_map(model),
            ).to(device)
        self.length = len(self.qpos)
        self.state_contact_dim = (
            self.cfg.contact_point_count if self.cfg.wm_vertex_contact else CONTACT_DIM
        )
        if self.cfg.wm_vertex_contact:
            self.state_contact_labels = torch.empty(self.length, 0, device=device, dtype=torch.bool)
            self.reference_contact = torch.empty(self.length, 0, device=device)
        else:
            self.state_contact_labels = self.motions.labels(
                'contact_labels20.npz', NAMES, 'contact', device, torch.bool
            )
            self.reference_contact = self.state_contact_labels * contact_strength(
                self.motions.labels(
                    'contact_labels20.npz', NAMES, 'distance', device, torch.float32
                ),
                self.cfg.contact_cutoff_m,
            )
        self.reference = from_mujoco(self.qpos, self.qvel, self.reference_contact)
        self.reference_origins = self.reference[0][self.motions.starts].clone()
        self.wrist_action_origins = self.qpos[self.motions.starts, :3].clone()
        self.wrist_initial_angles = self.qpos[self.motions.starts, 3:6].clone()
        self.reference_rotations = root_rotation(self.wrist_initial_angles)
        if self.cfg.wm_vertex_contact:
            self.contact_reference_offsets = torch.empty(self.length, 0, 3, device=device)
        else:
            self.contact_reference_offsets = (
                self.motions.labels('contact_labels20.npz', NAMES, 'world', device, torch.float32)
                - self.reference[0][:, None]
            )
        self._contact_model = model
        self._state_contact = None
        self._region_contact = None
        self._vertex_contact = None
        self.wm_contact_dim = CONTACT_DIM
        if self.cfg.wm_vertex_contact:
            self.wm_contact_dim = self.vertex_contact_query().count
            self.vertex_supervision_mask = self.vertex_contact_query().supervision_mask
        self.reference_axis_signs = torch.cat(
            [
                self.symmetry.reference_signs(self.symmetry.world_axis(rotations))
                for rotations in self.reference[1].split(self.motions.lengths.cpu().tolist())
            ]
        )
        with torch.no_grad():
            self.wrist_p, self.wrist_r = self.kin(self.qpos[:, : self.num_joints], wrist_only=True)
            if self.cfg.wrist_velocity_tracking:
                _, _, self.wrist_v, self.wrist_w = self.kin(
                    self.qpos[:, : self.num_joints],
                    wrist_only=True,
                    qd=self.qvel[:, : self.num_joints],
                )
        self.finger_body_ids = None
        if self.cfg.profile == "finger_geometry":
            self.prepare_finger_geometry(model)
        self.contact = None
        if self.cfg.contact_tracking:
            assert self.cfg.profile == "finger_geometry"
            if self.cfg.wm_vertex_contact:
                self.contact = self.vertex_contact_query()
            else:
                self.contact = self.state_contact_query()
                self.contact_labels = self.state_contact_labels
        lo, hi = torch.tensor(
            model.jnt_range[: self.num_joints].copy(), device=device, dtype=torch.float32
        ).T
        limited = torch.tensor(
            model.jnt_limited[: self.num_joints].copy(), device=device, dtype=torch.bool
        )
        self.hard_lo = torch.where(limited, lo, -torch.inf)
        self.hard_hi = torch.where(limited, hi, torch.inf)
        self.limit_scale = torch.tensor([0.005] * 3 + [0.05] * (self.num_joints - 3), device=device)
        self.soft_lo, self.soft_hi = (
            torch.where(
                limited, (lo + hi) / 2 - (hi - lo) * self.cfg.joint_limit_fraction / 2, -torch.inf
            ),
            torch.where(
                limited, (lo + hi) / 2 + (hi - lo) * self.cfg.joint_limit_fraction / 2, torch.inf
            ),
        )
        if self.cfg.hard_joint_limits:
            if not bool(limited[6:].all()) or not bool((lo[6:] < hi[6:]).all()):
                raise ValueError("Hard finger limits require finite, ordered model joint ranges")
            if not bool(torch.isfinite(lo[6:]).all() & torch.isfinite(hi[6:]).all()):
                raise ValueError("Non-finite finger joint range")

            self.soft_lo[6:], self.soft_hi[6:] = -torch.inf, torch.inf
        self.collision = None

        self.obs_noise = torch.tensor(
            [self.cfg.observation_noise[0]] * 3
            + [self.cfg.observation_noise[1]] * 6
            + [self.cfg.observation_noise[2]] * 3
            + [self.cfg.observation_noise[3]] * 3
            + [self.cfg.observation_noise[4]] * 3
            + [self.cfg.observation_noise[5]] * (self.num_joints - 3)
            + [self.cfg.observation_noise[6]] * 3
            + [self.cfg.observation_noise[7]] * (self.num_joints - 3)
            + [0.0] * (policy_contact_dim + physical_dim + self.num_actions),
            device=device,
        )
        if self.symmetry.spherical and self.cfg.policy_spherical_invariant:
            self.obs_noise[3:9] = 0

        if self.cfg.wm_vertex_contact and self.cfg.contact_tracking:
            from contactforge.tasks.contact.vertices import load_mhr_contacts

            self.vertex_reference_contact = load_mhr_contacts(
                self.motions,
                self.vertex_contact_query().point_ids,
                self.device,
                self.cfg.mhr_contact_labels_file,
            )
        elif not self.cfg.wm_vertex_contact and self.cfg.signed_contact:
            with torch.no_grad():
                frames = torch.arange(self.length, device=self.device)
                self.reference_contact = self.measure_contact(self.reference, frames)
                self.reference = (*self.reference[:6], self.reference_contact)

    def vertex_contact_query(self):
        if self._vertex_contact is None:
            from contactforge.tasks.contact.vertices import VertexContact
            from contactforge.tasks.contact.point_surface import PointObjectSurface

            field = PointObjectSurface(self._contact_model, self.device)
            self._vertex_contact = VertexContact(
                self._contact_model,
                field,
                self.device,
                self.cfg.contact_point_map,
                self.cfg.contact_point_count,
            )
        return self._vertex_contact

    def region_contact_query(self):
        if self._region_contact is None:
            from contactforge.tasks.contact.object_field import ObjectContact

            self._region_contact = ObjectContact(
                self._contact_model,
                self.data_dir,
                self.device,
                self.cfg.contact_sdf_resolution,
                self.cfg.contact_region_samples,
            )
        return self._region_contact

    def state_contact_query(self):
        if self._state_contact is None and self.cfg.signed_contact:
            from contactforge.tasks.contact.signed import SignedContact

            self._state_contact = SignedContact(
                self._contact_model, self.data_dir, self.device, self.cfg.contact_sdf_resolution
            )
        if self._state_contact is None:
            from contactforge.tasks.contact.semantic import SemanticContact

            self._state_contact = SemanticContact(
                self._contact_model,
                self.data_dir,
                self.device,
                batch_size=self.cfg.collision_batch_size,
            )
        return self._state_contact

    def contact_targets(self, state, frames):
        from contactforge.tasks.contact.semantic import swing_vectors

        if self.symmetry.discrete_only:
            aligned = self.symmetry.align_rotation(state[1], self.ref_state(frames)[1])
            delta = geometry_matmul(state[1], aligned.transpose(-1, -2))
            offsets = (
                geometry_matmul(
                    delta[..., None, :, :], self.contact_reference_offsets[frames][..., None]
                )
            ).squeeze(-1)
            return state[0][..., None, :] + offsets
        reference_axis, _ = self.axis_state(self.ref_state(frames))
        actual_axis, _ = self.axis_state(state)
        actual_axis = self.symmetry.align(reference_axis, actual_axis)
        return state[0][..., None, :] + swing_vectors(
            self.contact_reference_offsets[frames], reference_axis, actual_axis
        )

    def state_from_mujoco(self, qpos, qvel, frames, poses=None):
        state = from_mujoco(qpos, qvel)
        return (*state[:6], self.measure_contact(state, frames, poses))

    def measure_contact(self, state, frames, poses=None):
        if self.cfg.wm_vertex_contact:
            return self.vertex_contact_query().distances(state, self.kin, poses)
        if self.cfg.contact_all_regions:
            gaps = self.region_contact_query().distances(state, self.kin)
            return (
                gaps.clamp(-self.cfg.contact_cutoff_m, self.cfg.contact_cutoff_m)
                / self.cfg.contact_cutoff_m
            )
        active = self.state_contact_labels[frames]
        gaps = self.state_contact_query().gaps(
            state, self.kin, active, self.contact_targets(state, frames), self.cfg.contact_cutoff_m
        )
        return active * (
            gaps / self.cfg.contact_cutoff_m
            if self.cfg.signed_contact
            else contact_strength(gaps, self.cfg.contact_cutoff_m)
        )

    def object_features(self, frames):
        return self.object_condition.expand(*frames.shape, -1)

    def reward_upper_bound(self, frames):
        upper = torch.full_like(frames, 8.0, dtype=torch.float32)
        return upper

    def friction_features(self, frames):
        return self.friction_condition.expand(*frames.shape, -1)

    def world_model_context(self, context, frames):
        return self.friction_features(frames)

    def checkpoint_contract(self):
        contract = {
            "task": "spherical_object" if self.symmetry.spherical else "pen_axial_symmetry",
            **self.symmetry.contract,
            "state_version": STATE_VERSION,
            "contact_regions": [] if self.cfg.wm_vertex_contact else list(NAMES),
            **(
                {
                    'wm_vertex_contact': self.vertex_contact_query().signature,
                    'wm_contact_dim': self.wm_contact_dim,
                }
                if self.cfg.wm_vertex_contact
                else {}
            ),
            **({"signed_contact": True} if self.cfg.signed_contact else {}),
            **(
                {
                    "contact_observation": (
                        "mhr_mapped_points_collision_surface_metres_v1"
                        if self.cfg.wm_vertex_contact
                        else "all_regions_object_sdf_v1"
                    ),
                    **(
                        {
                            "contact_region_samples": self.cfg.contact_region_samples,
                            "contact_sdf_resolution": self.cfg.contact_sdf_resolution,
                        }
                        if not self.cfg.wm_vertex_contact
                        else {}
                    ),
                }
                if self.cfg.contact_all_regions
                else {}
            ),
            "policy_contact": self.cfg.policy_contact,
            "relative_reference": self.cfg.relative_reference,
            "relative_pose": self.relative_pose,
            "policy_spherical_invariant": self.cfg.policy_spherical_invariant,
        }
        if self.cfg.collision_mesh_profile:
            from contactforge.tasks.robot.collision_hulls import profile_signature

            contract['collision_mesh_profile'] = profile_signature(self.cfg.collision_mesh_profile)
        if self.cfg.relative_reference:
            contract['relative_action_origin'] = (
                'initial_wrist_pose_v1' if self.relative_pose else 'initial_wrist_translation_v1'
            )
        if self.symmetry.discrete_only:
            contract['task'] = 'object_discrete_symmetry'
        if self.position_curriculum.condition_dim:
            contract['position_curriculum_conditioning'] = 'critic_threshold_v1'
        return contract

    def validate_checkpoint(self, checkpoint):
        action_reference = checkpoint_action_reference(checkpoint)
        if action_reference is not None:
            np.testing.assert_allclose(
                action_reference,
                self.control.default_q.cpu().numpy(),
                atol=1e-6,
                rtol=0,
                err_msg='Checkpoint action reference differs',
            )
        saved = checkpoint.get("task_contract")
        if saved is not None:
            saved = {
                "policy_contact": True,
                "relative_reference": False,
                "relative_pose": False,
                "policy_spherical_invariant": False,
                **saved,
            }
        if saved is not None:
            saved = without_legacy_critic_conditioning(saved)
        if saved != self.checkpoint_contract():
            raise ValueError(
                "Checkpoint task/contact state/goal definition differs from this run. "
                "Changed state/goal dimensions require a fresh training output."
            )

    def limit_action(self, action, previous_action, previous_previous_action):
        if self.motion_limits is None:
            return action
        requested = self.control(action)
        previous = self.control(previous_action)
        previous_previous = self.control(previous_previous_action)
        target = self.motion_limits.project(
            requested,
            previous,
            previous_previous,
            self.control.target_lower,
            self.control.target_upper,
        )
        return (target - self.control.default_q) / self.control.action_scale

    def transition_reward(self, state, previous_state, frames=None):
        terms = (
            self.motion_limits.terms(state, previous_state)
            if self.motion_limits is not None
            else {}
        )
        return sum(terms.values(), torch.zeros_like(state[0][..., 0])) * self.control_dt

    def to(self, device):
        if torch.device(device) == self.device:
            return self
        task = SingleObjectTask(
            self.motions.directory,
            device,
            copy.copy(self.cfg),
            self.goal_stride,
            self.hand,
            self.control.default_q.cpu().tolist(),
            self.evaluation_state.settings if self.evaluation_state is not None else None,
        )
        if self.evaluation_state is not None:
            task.evaluation_state.load_state_dict(self.evaluation_state.state_dict())
        task.set_training_iteration(self.position_curriculum.iteration)
        return task

    def set_training_iteration(self, iteration):
        self.position_curriculum.set_iteration(iteration)

    def make_world_model(self, hidden):
        limits = self.motion_limits.velocity if self.cfg.hard_velocity_limits else None
        return PenWorldModel(
            copy.deepcopy(self.control),
            hidden,
            self.num_joints,
            context_dim=self.friction_condition.numel(),
            relative_reference=False,
            relative_pose=self.relative_pose,
            floor_position=self.floor_position,
            floor_normal=self.floor_normal,
            gravity=self.gravity,
            reference_contact=False,
            signed_contact=self.cfg.signed_contact,
            contact_dim=self.wm_contact_dim,
            distance_contact=self.cfg.wm_vertex_contact,
            distance_scale_m=self.cfg.wm_distance_scale_m,
            velocity_limits=limits,
            control_dt=self.control_dt,
            joint_bounds=(self.hard_lo[6:], self.hard_hi[6:])
            if self.cfg.hard_joint_limits
            else None,
        )

    def prepare_finger_geometry(self, model=None):
        if self.finger_body_ids is not None:
            return
        if model is None:
            model = load_scene(
                self.data_dir / "scene.xml",
                self.cfg.ignore_wrist_table_penetration,
                self.hand,
                self.cfg.collision_mesh_profile,
            )
        bodies, offsets = self.hand.geometry_points(model)
        self.finger_body_ids = torch.tensor(bodies, device=self.device)
        self.finger_offsets = torch.tensor(offsets, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            points = self.finger_points(self.qpos[:, : self.num_joints])
            self.reference_finger_relative = points - self.reference[0][:, None, None, :]

    def finger_points(self, q, poses=None):
        positions, rotations = self.kin(q) if poses is None else poses
        return positions[..., self.finger_body_ids, :] + (
            geometry_matmul(
                rotations[..., self.finger_body_ids, :, :], self.finger_offsets[..., None]
            )
        ).squeeze(-1)

    def finger_geometry_errors(self, state, frames, poses=None):
        relative = self.finger_points(state[4], poses) - state[0][..., None, None, :]
        reference = self.reference_finger_relative[frames.clamp(max=self.length - 1)]
        return (relative - reference).square().sum(-1)

    def ref_state(self, frames):
        return tuple(x[frames.clamp(0, self.length - 1)] for x in self.reference)

    def axis_state(self, state):
        axis = self.symmetry.world_axis(state[1])
        return axis, (
            torch.zeros_like(axis)
            if self.symmetry.spherical
            else torch.linalg.cross(state[3], axis)
        )

    def reference_origin(self, frames):
        return self.reference_origins[self.motions.motion_ids(frames)]

    def reference_rotation(self, frames):
        return self.reference_rotations[self.motions.motion_ids(frames)]

    def physical_context(self, frames):
        inverse = self.reference_rotation(frames).transpose(-1, -2)
        height = ((self.reference_origin(frames) - self.floor_position) * self.floor_normal).sum(
            -1, keepdim=True
        )
        return torch.cat(
            (height, rotate(inverse, self.floor_normal), rotate(inverse, self.gravity)), -1
        )

    def policy_features(self, state, frames):
        height = ()
        if self.relative_pose:
            state = pose_state(
                state, self.reference_origin(frames), self.reference_rotation(frames)
            )
            height = (self.physical_context(frames),)
        elif self.cfg.relative_reference:
            origin = self.reference_origin(frames)
            state = relative_state(state, origin)

            height = (origin[..., 2:3],)
        return torch.cat(
            (
                features(
                    state,
                    self.cfg.policy_contact,
                    self.symmetry.spherical and self.cfg.policy_spherical_invariant,
                ),
                *height,
            ),
            -1,
        )

    def policy_action_to_world(self, action, frames):
        if not self.cfg.relative_reference:
            return action
        origin = self.wrist_action_origins[self.motions.motion_ids(frames)]
        if self.relative_pose:
            rotation = self.reference_rotation(frames)
            target_p = origin + rotate(rotation, action[..., :3] * self.control.action_scale[:3])
            target_r = geometry_matmul(
                rotation, so3_exp(action[..., 3:6] * self.control.action_scale[3:6])
            )
            angles = root_angles(
                target_r, self.wrist_initial_angles[self.motions.motion_ids(frames)]
            )
            target = torch.cat((target_p, angles), -1)
            return torch.cat(
                (
                    (target - self.control.default_q[:6]) / self.control.action_scale[:6],
                    action[..., 6:],
                ),
                -1,
            )
        shift = (origin - self.control.default_q[:3]) / self.control.action_scale[:3]
        return torch.cat((action[..., :3] + shift, action[..., 3:]), -1)

    def world_action_to_policy(self, action, frames):
        if not self.cfg.relative_reference:
            return action
        origin = self.wrist_action_origins[self.motions.motion_ids(frames)]
        if self.relative_pose:
            target = self.control.default_q[:6] + self.control.action_scale[:6] * action[..., :6]
            inverse = self.reference_rotation(frames).transpose(-1, -2)
            local = torch.cat(
                (
                    rotate(inverse, target[..., :3] - origin),
                    so3_log(geometry_matmul(inverse, root_rotation(target[..., 3:6]))),
                ),
                -1,
            )
            return torch.cat((local / self.control.action_scale[:6], action[..., 6:]), -1)
        shift = (origin - self.control.default_q[:3]) / self.control.action_scale[:3]
        return torch.cat((action[..., :3] - shift, action[..., 3:]), -1)

    def obs(self, state, previous_action, context, frames):
        return torch.cat(
            (
                self.policy_features(state, frames),
                self.world_action_to_policy(previous_action, frames),
            ),
            -1,
        )

    def add_noise(self, obs):
        return obs + (2 * torch.rand_like(obs) - 1) * self.obs_noise

    def goal(self, frames, num_frames):
        indices = self.motions.advance(
            frames[..., None],
            self.goal_stride * torch.arange(1, num_frames + 1, device=self.device),
        )
        reference = self.ref_state(indices)
        p, _, v, _, q, qd, contact = reference
        axis, axis_vel = self.axis_state(reference)
        signs = self.reference_axis_signs[indices]
        axis, axis_vel = axis * signs, axis_vel * signs
        wrist_p = self.wrist_p[indices]
        wrist_r = self.wrist_r[indices]
        if self.relative_pose:
            origin = self.reference_origin(indices)
            rotation = self.reference_rotation(indices)
            inverse = rotation.transpose(-1, -2)
            reference = pose_state(reference, origin, rotation)
            p, _, v, _, q, qd, contact = reference
            wrist_p, wrist_r = rotate(inverse, wrist_p - origin), geometry_matmul(inverse, wrist_r)
            if not self.symmetry.spherical:
                axis, axis_vel = rotate(inverse, axis), rotate(inverse, axis_vel)
        elif self.cfg.relative_reference:
            origin = self.reference_origin(frames)[..., None, :]
            p, wrist_p = p - origin, wrist_p - origin
            q = torch.cat((q[..., :3] - origin, q[..., 3:]), -1)
        parts = (q, qd, p, axis, v, axis_vel, wrist_p, mat_to_6d(wrist_r))
        if self.cfg.policy_contact:
            parts += (contact,)
        if self.symmetry.discrete_only:
            parts += (mat_to_6d(reference[1]), reference[3])
        return torch.cat(parts, -1).flatten(-2)

    def errors(self, state, frames):
        return rewards.errors(self, state, frames)

    def action_rate_cost(self, action, previous_action, dt=None):
        return rewards.action_rate_cost(self, action, previous_action, dt)

    def reward(self, state, frames, action, previous_action, poses=None, return_components=False):
        return rewards.reward(
            self, state, frames, action, previous_action, poses, return_components
        )

    def constraint_terms(self, state, poses=None):
        return rewards.constraint_terms(self, state, poses)

    def state_tracking_terms(self, state, frames, poses=None):
        return rewards.state_tracking_terms(self, state, frames, poses)

    def contact_quality(self, state, frames, poses=None):
        return rewards.contact_quality(self, state, frames, poses)

    def termination_errors(self, state, frames):
        return termination.termination_errors(self, state, frames)

    def termination(self, state, frames):
        return termination.termination(self, state, frames)

    def soft_termination(self, state, frames):
        return torch.maximum(
            termination.soft_termination(self, state, frames),
            (frames >= self.motions.frame_end[frames]).to(state[0].dtype),
        )

    def critic_features(self, state, frames, normalized_context):
        policy = self.policy_features(state, frames)
        ref = self.ref_state(frames)
        axis, _ = self.axis_state(state)
        reference_axis, _ = self.axis_state(ref)
        reference_axis = self.symmetry.align(axis, reference_axis)
        orientation = ()
        if self.symmetry.discrete_only:
            aligned = self.symmetry.align_rotation(state[1], ref[1])
            reference_axis = self.symmetry.world_axis(aligned)
            orientation = (mat_to_6d(aligned) - mat_to_6d(state[1]),)
        if self.relative_pose:
            rotation = self.reference_rotation(frames)
            inverse = rotation.transpose(-1, -2)
            if not self.symmetry.spherical:
                axis, reference_axis = rotate(inverse, axis), rotate(inverse, reference_axis)
            if self.symmetry.discrete_only:
                orientation = (
                    mat_to_6d(geometry_matmul(inverse, aligned))
                    - mat_to_6d(geometry_matmul(inverse, state[1])),
                )
            origin = self.reference_origin(frames)
            state, ref = pose_state(state, origin, rotation), pose_state(ref, origin, rotation)
        return torch.cat(
            (
                policy,
                ref[0] - state[0],
                reference_axis - axis,
                ref[4] - state[4],
                *((ref[6] - state[6],) if self.cfg.policy_contact else ()),
                normalized_context,
                *orientation,
            ),
            -1,
        )

    def normalize_context(self, context):
        return context

    def valid_imagination_start(self, frames, horizon):
        return frames < self.motions.frame_end[frames]

    def advance_frames(self, frames):
        return self.motions.advance(frames)
