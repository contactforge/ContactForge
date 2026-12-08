from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from fractions import Fraction

import mujoco
import numpy as np
import torch

from contactforge.utils.geometry import flatten_state, unflatten_state
from contactforge.tasks.task_spec import CONTACTFORGE_STATE_KEY, CONTACTFORGE_TRANSITION_KEY

from contactforge.tasks.multi_object import make_task
from contactforge.tasks.robot.scene import load_scene
from contactforge.tasks.robot.hand import position_control_map


def physics_steps_for_control_step(step, control_hz, physics_hz=1000):
    control, physics = Fraction(str(control_hz)), Fraction(str(physics_hz))
    if step < 0 or int(step) != step or not 0 < control <= physics:
        raise ValueError("Expected a nonnegative step and 0 < control_hz <= physics_hz")
    ratio = physics / control
    return (
        step + 1
    ) * ratio.numerator // ratio.denominator - step * ratio.numerator // ratio.denominator


@dataclass
class StepState:
    obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict


class MotionTrackingEnv:
    def __init__(
        self,
        data_dir,
        num_envs=16,
        device="cpu",
        backend="cpu",
        gamma=None,
        max_episode_steps=None,
        nconmax=512,
        njmax=2048,
        nccdmax=None,
        from_start_fraction=1.0,
        goal_stride=None,
        auto_reset=True,
        reward_cfg=None,
        start_frame=0,
        reset_sampling_weights=(0.5, 0.4, 0.1),
        reset_difficulty_temperature=25.0,
        reset_history_decay=0.999,
        action_reference=None,
        evaluation_settings=None,
        shared_warp_env=None,
        warp_pool=None,
        bound_ccd_workspace=False,
    ):
        self.device = torch.device(device)
        self.synchronous_finite_check = os.environ.get("PENLAB_SYNCHRONOUS_CHECKS") == "1"
        self.num_envs, self.backend = num_envs, backend
        self.warp_pool = warp_pool if backend == "warp" else None
        self.auto_reset = auto_reset
        if not 0 <= from_start_fraction <= 1:
            raise ValueError("from_start_fraction must be in [0, 1]")
        self.from_start_fraction = from_start_fraction
        self.reset_sampling_weights = reset_sampling_weights
        self.reset_difficulty_temperature = reset_difficulty_temperature
        self.reset_history_decay = reset_history_decay
        if any(w < 0 for w in reset_sampling_weights) or not np.isclose(
            sum(reset_sampling_weights), 1
        ):
            raise ValueError("reset_sampling_weights must be nonnegative and sum to one")
        self.mdp = make_task(
            data_dir,
            device,
            cfg=reward_cfg,
            goal_stride=goal_stride,
            action_reference=action_reference,
            evaluation_settings=evaluation_settings,
        )
        self.gamma = 0.99 ** (50 / self.mdp.frequency) if gamma is None else gamma
        self.frames_per_second = int(round(self.mdp.frequency))
        if (
            isinstance(start_frame, bool)
            or not isinstance(start_frame, int)
            or start_frame < 0
            or bool((start_frame >= self.mdp.motions.lengths - 1).any())
        ):
            raise ValueError(
                "start_frame must be an integer with at least one reference transition remaining"
            )
        self.start_frame = start_frame
        self.max_episode_steps = (
            int(self.mdp.motions.lengths.max()) - 1 - self.start_frame
            if max_episode_steps is None
            else max_episode_steps
        )
        self.model = load_scene(
            self.mdp.data_dir / "scene.xml",
            self.mdp.cfg.ignore_wrist_table_penetration,
            self.mdp.hand,
            self.mdp.cfg.collision_mesh_profile,
        )
        from contactforge.tasks.robot.torque_limits import apply_torque_limits

        self.torque_limits = apply_torque_limits(
            self.model, self.mdp.hand, self.mdp.cfg.hand_torque_scale
        )
        self.velocity_projector = None
        if self.mdp.cfg.hard_velocity_limits or self.mdp.cfg.hard_joint_limits:
            from contactforge.tasks.robot.hard_velocity import HardVelocityProjector

            self.velocity_projector = HardVelocityProjector(
                self.model,
                self.mdp.motion_limits.velocity if self.mdp.cfg.hard_velocity_limits else None,
                num_envs,
                self.device,
                hard_joint_limits=self.mdp.cfg.hard_joint_limits,
            )
        self.control_map = torch.tensor(
            position_control_map(self.model), device=device, dtype=torch.float32
        )
        self.control_step = 0
        self.substeps = physics_steps_for_control_step(
            self.control_step, self.mdp.frequency, 1 / self.model.opt.timestep
        )
        self.state = None
        self.frames = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.ep_step = torch.zeros_like(self.frames)
        self.start_bin = torch.zeros_like(self.frames)
        self.ep_ret = torch.zeros(num_envs, device=device)
        self.ep_disc_ret = torch.zeros_like(self.ep_ret)
        self.previous_action = torch.zeros(num_envs, self.mdp.num_actions, device=device)
        self.previous_previous_action = torch.zeros_like(self.previous_action)
        self.context = torch.zeros(num_envs, 1, device=device)
        starts = self.mdp.motions.starts.cpu().tolist()
        ends = self.mdp.motions.ends.cpu().tolist()
        bins = [
            torch.arange(start + self.start_frame, end, self.frames_per_second, device=device)
            for start, end in zip(starts, ends)
        ]
        self.bin_start = torch.cat(bins)
        self.bin_counts = torch.tensor([len(b) for b in bins], device=device)
        self.bin_offsets = self.bin_counts.cumsum(0) - self.bin_counts
        self.bin_motion = torch.repeat_interleave(
            torch.arange(len(bins), device=device), self.bin_counts
        )
        self.bin_return = torch.zeros(len(self.bin_start), device=device)
        self.bin_average = 1.0 / self.bin_counts[self.bin_motion].float()
        self.graph = None
        self.step_graphs = {}
        self.reset_graph = None

        self.use_cuda_graph = (
            backend == "warp" and os.environ.get("PENLAB_DISABLE_CUDA_GRAPH") != "1"
        )
        self.peak_contacts = torch.zeros((), device=self.device, dtype=torch.int32)
        self.peak_constraints = torch.zeros_like(self.peak_contacts)
        self.epa_warning_world_steps = torch.zeros_like(self.peak_contacts)
        if backend == "cpu":
            self.data = [mujoco.MjData(self.model) for _ in range(num_envs)]
        elif backend == "warp":
            import mujoco_warp as mjw
            import warp as wp

            self.wp, self.mjw = wp, mjw
            wp.init()

            self.torch_stream = (
                shared_warp_env.torch_stream
                if shared_warp_env is not None
                else torch.cuda.Stream(device=self.device)
            )
            self.stream = wp.stream_from_torch(self.torch_stream)
            pooled = self.warp_pool.find(self) if self.warp_pool is not None else None
            with self.warp_scope():
                if pooled is None:
                    self.warp_model = mjw.put_model(self.model)
                    if bound_ccd_workspace and not self.model.nflex and not self.model.nhfield:
                        from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
                        from mujoco_warp._src.math import upper_trid_index
                        from mujoco_warp._src.types import CollisionType, GeomType

                        pairs = sum(
                            self.warp_model.geom_pair_type_count[
                                upper_trid_index(len(GeomType), a.value, b.value)
                            ]
                            for (a, b), kind in MJ_COLLISION_TABLE.items()
                            if kind == CollisionType.CONVEX
                        )
                        nccdmax = min(nconmax if nccdmax is None else nccdmax, max(1, int(pairs)))
                    self.warp_data = mjw.put_data(
                        self.model,
                        mujoco.MjData(self.model),
                        nworld=num_envs,
                        nconmax=nconmax,
                        njmax=njmax,
                        nccdmax=nccdmax,
                    )
                else:
                    self.warp_model = pooled['owner'].warp_model
                    self.warp_data = pooled['owner'].warp_data
                    self.mdp.collision = pooled['owner'].mdp.collision
                self.qpos = wp.to_torch(self.warp_data.qpos)
                self.qvel = wp.to_torch(self.warp_data.qvel)
                self.ctrl = wp.to_torch(self.warp_data.ctrl)
            from contactforge.utils.warp_graph import _Workspace

            self.warp_workspace = (
                shared_warp_env.warp_workspace
                if shared_warp_env is not None
                else _Workspace(wp, str(self.device), size_classes=self.warp_pool is not None)
            )
            self.share_warp_workspace(self.mdp)
            if self.warp_pool is not None:
                self.warp_pool.register(self)
        else:
            raise ValueError(backend)

    def share_warp_workspace(self, mdp):
        if self.warp_pool is not None and mdp.physics_signature == self.mdp.physics_signature:
            pooled = self.warp_pool.find(self)
            if pooled is not None:
                mdp.collision = pooled['owner'].mdp.collision
        collision = mdp.collision
        if hasattr(collision, "external"):
            collision = collision.external
        if self.backend == "warp" and hasattr(collision, "_warp_contexts"):
            collision.torch_stream = self.torch_stream
            collision.stream = self.stream
            collision.workspace = self.warp_workspace

        for task in getattr(mdp, "objects", ()):
            self.share_warp_workspace(task)

    @contextmanager
    def warp_scope(self):
        current = torch.cuda.current_stream(self.device)
        self.torch_stream.wait_stream(current)
        with self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.stream):
            yield
        current.wait_stream(self.torch_stream)

    def _warp_substeps(self):
        if self.velocity_projector is not None:
            self.velocity_projector.clear()
        for substep in range(self.substeps):
            self.mjw.step(self.warp_model, self.warp_data)
            if self.velocity_projector is not None:
                self.velocity_projector.warp_step(self.warp_data)

    def physical_state(self, *, with_poses=False):
        if self.warp_pool is not None:
            self.warp_pool.activate(self)
        if self.backend == "cpu":
            qp = torch.tensor(
                np.stack([d.qpos for d in self.data]), device=self.device, dtype=torch.float32
            )
            qv = torch.tensor(
                np.stack([d.qvel for d in self.data]), device=self.device, dtype=torch.float32
            )
        else:
            qp, qv = self.qpos.clone(), self.qvel.clone()
        poses = None
        if with_poses and getattr(self.mdp.cfg, 'wm_vertex_contact', False):
            poses = self.mdp.kin(qp[..., : self.mdp.num_joints])
            physical = self.mdp.state_from_mujoco(qp, qv, self.frames, poses=poses)
        else:
            physical = self.mdp.state_from_mujoco(qp, qv, self.frames)
        return (physical, poses) if with_poses else physical

    def sample_frames(self, count):
        scores = (
            -self.reset_difficulty_temperature
            * self.bin_return
            / (self.mdp.max_step_reward / (1 - self.gamma))
        )
        maxima = scores.new_full((self.mdp.motions.count,), -torch.inf)
        maxima.scatter_reduce_(0, self.bin_motion, scores, reduce='amax')
        soft = torch.exp(scores - maxima[self.bin_motion])
        sums = scores.new_zeros(self.mdp.motions.count).scatter_add_(0, self.bin_motion, soft)
        soft = soft / sums[self.bin_motion]
        self.bin_average.mul_(self.reset_history_decay).add_((1 - self.reset_history_decay) * soft)
        average_sums = sums.new_zeros(sums.shape).scatter_add_(0, self.bin_motion, self.bin_average)
        probabilities = (
            self.reset_sampling_weights[0] / self.bin_counts[self.bin_motion]
            + self.reset_sampling_weights[1] * soft
            + self.reset_sampling_weights[2] * self.bin_average / average_sums[self.bin_motion]
        )
        bins = torch.multinomial(probabilities, count, replacement=True)
        motion = self.bin_motion[bins]
        start = self.bin_start[bins]
        end = torch.minimum(start + self.frames_per_second, self.mdp.motions.ends[motion])
        frames = start + (torch.rand(count, device=self.device) * (end - start)).long()
        from_start = torch.rand(count, device=self.device) < self.from_start_fraction
        frames = torch.where(from_start, self.mdp.motions.starts[motion] + self.start_frame, frames)
        bins = torch.where(from_start, self.bin_offsets[motion], bins)
        return frames, bins

    @torch.no_grad()
    def reset(self, ids=None, frames=None, *, physical=None):
        if self.warp_pool is not None:
            self.warp_pool.activate(self)
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        if frames is None:
            frames, bins = self.sample_frames(len(ids))
        else:
            frames = torch.as_tensor(frames, device=self.device, dtype=torch.long).expand(len(ids))
            motion = self.mdp.motions.motion_ids(frames)
            local = frames - self.mdp.motions.starts[motion]
            if bool(
                ((local < self.start_frame) | (local >= self.mdp.motions.lengths[motion] - 1)).any()
            ):
                raise ValueError('Reset frame must lie within a trajectory and precede its end')
            bins = self.bin_offsets[motion] + (local - self.start_frame) // self.frames_per_second
        self.frames[ids], self.start_bin[ids] = frames, bins
        self.ep_step[ids], self.ep_ret[ids], self.ep_disc_ret[ids] = 0, 0, 0
        self.previous_action[ids] = 0
        qp, qv = self.mdp.qpos[frames].clone(), self.mdp.qvel[frames].clone()
        if self.mdp.cfg.hard_joint_limits:
            part = slice(6, self.mdp.num_joints)
            lo, hi = self.mdp.hard_lo[6:], self.mdp.hard_hi[6:]
            qp[:, part] = qp[:, part].clamp(lo, hi)
            outward = ((qp[:, part] <= lo) & (qv[:, part] < 0)) | (
                (qp[:, part] >= hi) & (qv[:, part] > 0)
            )
            qv[:, part] = torch.where(outward, 0.0, qv[:, part])
        reset_ctrl = qp[:, : self.mdp.num_joints] @ self.control_map.T
        if self.mdp.motion_limits is not None:
            limits = self.mdp.motion_limits.velocity
            qv[:, 6 : self.mdp.num_joints] = qv[:, 6 : self.mdp.num_joints].clamp(-limits, limits)
            reset_ctrl = reset_ctrl.clamp(
                self.mdp.control.target_lower, self.mdp.control.target_upper
            )
        self.previous_action[ids] = (
            reset_ctrl - self.mdp.control.default_q
        ) / self.mdp.control.action_scale
        self.previous_previous_action[ids] = self.previous_action[ids]
        if self.backend == "cpu":
            for i, p, v, ctrl in zip(
                ids.tolist(), qp.cpu().numpy(), qv.cpu().numpy(), reset_ctrl.cpu().numpy()
            ):
                data = self.data[i]
                mujoco.mj_resetData(self.model, data)
                data.qpos[:], data.qvel[:], data.ctrl[:] = p, v, ctrl
                mujoco.mj_forward(self.model, data)
        else:
            self.qpos[ids], self.qvel[ids], self.ctrl[ids] = qp, qv, reset_ctrl
            for key in ("qacc_warmstart", "qfrc_applied", "xfrc_applied", "time"):
                self.wp.to_torch(getattr(self.warp_data, key))[ids] = 0
            with self.warp_scope():
                if self.use_cuda_graph:
                    if self.reset_graph is None:
                        from contactforge.utils.warp_graph import WarpGraph

                        self.reset_graph = WarpGraph(
                            self.wp, str(self.device), self.stream, workspace=self.warp_workspace
                        )
                    self.reset_graph.run(lambda: self.mjw.forward(self.warp_model, self.warp_data))
                else:
                    self.mjw.forward(self.warp_model, self.warp_data)
        if physical is None and self.state is None:
            self.state = self.current_state()
        else:
            if physical is None:
                physical = unflatten_state(
                    self.state.info[CONTACTFORGE_STATE_KEY]['s'],
                    getattr(self.mdp, "num_objects", 1),
                    getattr(self.mdp, "state_contact_dim", 20),
                )

            reset_physical = self.mdp.state_from_mujoco(qp, qv, self.frames[ids])
            updated = tuple(value.clone() for value in physical)
            for value, reset_value in zip(updated, reset_physical):
                value[ids] = reset_value
            self.state = self.current_state(updated)
        return self.state

    def current_state(self, physical=None):
        physical = self.physical_state() if physical is None else physical
        zeros = torch.zeros(self.num_envs, device=self.device)
        info = {
            "s": flatten_state(physical),
            "f": self.frames.clone(),
            "xi": self.context.clone(),
            "a_prev": self.previous_action.clone(),
            "ep_step": self.ep_step.clone(),
        }
        return StepState(
            self.mdp.obs(physical, self.previous_action, self.context, self.frames),
            zeros,
            zeros.bool(),
            zeros.bool(),
            {CONTACTFORGE_STATE_KEY: info},
        )

    def init_state(self):
        return self.reset()

    @torch.no_grad()
    def step(self, action):
        return self.finish_step(*self.begin_step(action))

    @torch.no_grad()
    def begin_step(self, action):
        if self.warp_pool is not None:
            self.warp_pool.activate(self)
        if self.state is None:
            self.init_state()
        self.substeps = physics_steps_for_control_step(
            self.control_step, self.mdp.frequency, 1 / self.model.opt.timestep
        )
        old = self.state.info[CONTACTFORGE_STATE_KEY]
        action = self.mdp.limit_action(action, self.previous_action, self.previous_previous_action)
        control = self.mdp.control(action)
        if self.backend == "cpu":
            for data, target in zip(self.data, control.cpu().numpy()):
                data.ctrl[:] = target
            if self.velocity_projector is not None:
                self.velocity_projector.clear()
                for substep in range(self.substeps):
                    for world, data in enumerate(self.data):
                        mujoco.mj_step(self.model, data)
                        self.velocity_projector.cpu_step(world, data)
            else:
                for data in self.data:
                    mujoco.mj_step(self.model, data, nstep=self.substeps)
        else:
            self.ctrl.copy_(control)
            with self.warp_scope():
                if self.use_cuda_graph:
                    graph_key = self.substeps
                    if graph_key not in self.step_graphs:
                        from contactforge.utils.warp_graph import WarpGraph

                        graph = WarpGraph(
                            self.wp, str(self.device), self.stream, workspace=self.warp_workspace
                        )
                        self.step_graphs[graph_key] = graph
                    self.graph = self.step_graphs[graph_key]
                    self.graph.run(self._warp_substeps)
                else:
                    self._warp_substeps()
            contacts = self.wp.to_torch(self.warp_data.nacon).max()
            constraints = self.wp.to_torch(self.warp_data.nefc).max()
            self.peak_contacts = torch.maximum(self.peak_contacts, contacts)
            self.peak_constraints = torch.maximum(self.peak_constraints, constraints)
            torch._assert_async(
                (contacts <= self.warp_data.naconmax) & (constraints <= self.warp_data.njmax),
                "MuJoCo Warp contact/constraint capacity exceeded",
            )
            from mujoco_warp._src.types import OverflowType

            overflow = self.wp.to_torch(self.warp_data.overflow)

            epa_flag = int(OverflowType.EPA_HORIZON)
            self.epa_warning_world_steps += ((overflow & epa_flag) != 0).sum()
            torch._assert_async(
                ((overflow & ~epa_flag) == 0).all(),
                "MuJoCo Warp contact/constraint/CCD capacity exceeded",
            )
        return action, old

    @torch.no_grad()
    def finish_step(self, action, old):
        self.control_step += 1
        self.frames = self.mdp.advance_frames(self.frames)
        evaluation = getattr(self, '_evaluation_fn', None)
        components = None
        if evaluation is None:
            physical, poses = self.physical_state(with_poses=True)
            previous_physical = unflatten_state(
                old["s"],
                getattr(self.mdp, "num_objects", 1),
                getattr(self.mdp, "state_contact_dim", 20),
            )
            if getattr(self, "record_reward_components", False):
                reward, components = self.mdp.reward(
                    physical,
                    self.frames,
                    action,
                    self.previous_action,
                    poses=poses,
                    return_components=True,
                )
            else:
                reward = self.mdp.reward(
                    physical, self.frames, action, self.previous_action, poses=poses
                )
            reward = reward + self.mdp.transition_reward(physical, previous_physical, self.frames)
            hard = self.mdp.termination(physical, self.frames)
        else:
            if self.warp_pool is not None:
                self.warp_pool.activate(self)
            physical, reward, hard, poses, components = evaluation(
                self.qpos.clone(),
                self.qvel.clone(),
                self.frames,
                action,
                self.previous_action,
                old['s'],
            )
            previous_physical = unflatten_state(
                old["s"],
                getattr(self.mdp, "num_objects", 1),
                getattr(self.mdp, "state_contact_dim", 20),
            )
        next_flat = flatten_state(physical)
        finite = torch.isfinite(next_flat).all()
        if self.device.type == "cuda" and not self.synchronous_finite_check:
            torch._assert_async(finite, "Non-finite physical state")
        elif not finite:
            raise RuntimeError("Non-finite physical state")
        self.ep_disc_ret += self.gamma**self.ep_step * reward
        self.ep_ret += reward
        self.ep_step += 1
        timeout = (self.frames >= self.mdp.motions.frame_end[old["f"]]) | (
            self.ep_step >= self.max_episode_steps
        )
        done = hard | timeout

        transition = {
            "s": old["s"],
            "s1": next_flat,
            "a": action.clone(),
            "a_prev": old["a_prev"],
            "xi": old["xi"],
            "r": reward,
            "f": old["f"],
            "ep_step": old["ep_step"],
            "term": hard,
            "done": done,
        }
        if poses is not None:
            transition.update(hand_positions=poses[0], hand_rotations=poses[1])
        self.previous_previous_action.copy_(self.previous_action)
        self.previous_action.copy_(action)

        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel():
            transition.update(self._episode_statistics(done_ids, hard))
            if self.auto_reset:
                self.reset(done_ids, physical=physical)
            else:
                self.state = self.current_state(physical)
        else:
            self.state = self.current_state(physical)
        self.state.reward, self.state.terminated, self.state.truncated = reward, hard, timeout
        self.state.info[CONTACTFORGE_TRANSITION_KEY] = transition
        if components is not None:
            hand, obj = components.unbind(-1)
            self.state.info["reward_components"] = torch.stack(
                (reward, hand, obj, reward - hand - obj), -1
            ).mean(0)
        return self.state

    def _episode_statistics(self, done_ids, hard):
        lengths = self.ep_step[done_ids].float()
        episode_returns = self.ep_ret[done_ids]
        bootstrap = torch.where(
            hard[done_ids],
            0,
            self.gamma**lengths * episode_returns / lengths / (1 - self.gamma),
        )
        returns = self.ep_disc_ret[done_ids] + bootstrap
        bins = self.start_bin[done_ids]
        sums, counts = torch.zeros_like(self.bin_return), torch.zeros_like(self.bin_return)
        sums.scatter_add_(0, bins, returns)
        counts.scatter_add_(0, bins, torch.ones_like(returns))

        self.bin_return.copy_(
            torch.where(
                counts > 0,
                0.8 * self.bin_return + 0.2 * sums / counts.clamp(min=1),
                self.bin_return,
            )
        )
        return {
            "ep_len": lengths,
            "ep_ret_norm": episode_returns / (lengths * self.mdp.max_step_reward),
        }
