from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from functools import partial

from contactforge.envs.world_model_env import WorldModelEnv

import torch
import torch.nn as nn

from contactforge.tasks.task_spec import (
    CONTACTFORGE_STATE_KEY,
    CONTACTFORGE_TRANSITION_KEY,
)

from contactforge import models as networks
from contactforge.learners import wm_learner
from contactforge.utils.torch_ops import clip_grad_norm
from contactforge.tasks.robot.control import policy_action_to_control
from contactforge.utils.geometry import unflatten_state
from contactforge.models import Critic, WorldModel, mlp
from contactforge.replay_buffer import ReplayBuffer


from contactforge.runners.config import LearningConfig


def _empty_stats() -> dict[str, list[torch.Tensor]]:
    return {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": [], "reward_components": []}


class SequenceLearner:
    def __init__(
        self,
        env,
        cfg: LearningConfig,
        log_dir: str | Path,
        device: str | torch.device | None = None,
        backend: str = "",
        shared_learner=None,
    ):
        if cfg.amp not in ("none", "bf16", "fp16"):
            raise ValueError(f"amp must be 'none', 'bf16' or 'fp16', got {cfg.amp!r}")
        if cfg.utd <= 0:
            raise ValueError("utd must be positive")
        if cfg.test_hidden_dims is not None and not cfg.test_hidden_dims:
            raise ValueError("test_hidden_dims must be nonempty when provided")
        if cfg.hist_stride < 1:
            raise ValueError("hist_stride must be positive")

        self.env = env
        env.record_reward_components = True
        self.cfg = cfg
        self.backend = backend
        if cfg.compile:
            from contactforge.utils.torch_ops import configure_compilation

            configure_compilation()
        self.training_evaluator = None
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.env_device = torch.device(env.device)
        self.device = self.env_device if device is None else torch.device(device)

        self._bridged = self.device != self.env_device
        mdp = env.mdp
        self.mdp = mdp.to(self.device) if self._bridged else mdp

        torch.backends.cuda.matmul.allow_tf32 = cfg.amp == "none"
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        networks.AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)

        self.wm = (
            self._make_world_model().to(self.device)
            if shared_learner is None
            else shared_learner.wm
        )
        self.pi = self._make_policy().to(self.device)
        position = getattr(self.mdp, 'position_curriculum', None)
        self.critic_condition_dim = position.condition_dim if position is not None else 0
        self.critic = Critic(
            self._critic_input_dim(),
            hidden=cfg.critic_hidden,
            fixed_tail_dim=self.critic_condition_dim,
        ).to(self.device)
        if cfg.test_hidden_dims is not None:
            self.critic.net = mlp(self._critic_input_dim(), cfg.test_hidden_dims, 1).to(self.device)
        if shared_learner is None:
            networks.configure_normalization(
                self.wm,
                cfg.norm_eps,
                None if cfg.wm_norm_continuous else cfg.norm_max_count,
                integer_count=True,
            )
        for module in (self.pi, self.critic):
            networks.configure_normalization(module, cfg.norm_eps, cfg.norm_max_count)
        self.wm.out_norm.eps = cfg.wm_output_norm_eps
        self.pi_avg = None
        if cfg.pi_ema > 0:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

            self.pi_avg = AveragedModel(
                self.pi, multi_avg_fn=get_ema_multi_avg_fn(cfg.pi_ema), use_buffers=True
            )
        if cfg.wm_full_graph and (
            self.device.type != 'cuda' or cfg.amp != 'bf16' or cfg.wm_microbatch
        ):
            raise ValueError('wm_full_graph requires CUDA, BF16 and wm_microbatch=0')
        self.opt_wm = (
            torch.optim.Adam(
                self.wm.parameters(), lr=cfg.lr, betas=tuple(cfg.wm_betas), eps=cfg.optimizer_eps
            )
            if shared_learner is None
            else shared_learner.opt_wm
        )
        self.opt_pi = torch.optim.Adam(
            self.pi.parameters(), lr=cfg.lr, betas=tuple(cfg.pi_betas), eps=cfg.optimizer_eps
        )
        self.opt_v = torch.optim.Adam(
            self.critic.parameters(),
            lr=cfg.lr,
            betas=tuple(cfg.critic_betas),
            eps=cfg.optimizer_eps,
        )

        self._wm_full_graph_runner = None
        if cfg.wm_full_graph:
            if shared_learner is None:
                from contactforge.learners.full_wm_graph import configure_optimizer

                configure_optimizer(self)
            else:
                self._wm_full_graph_skips = shared_learner._wm_full_graph_skips

        self.scalers = {
            name: torch.amp.GradScaler(
                "cuda", enabled=cfg.amp == "fp16" and self.device.type == "cuda", init_scale=128.0
            )
            for name in ("wm", "pi", "v")
        }
        self.amp_skipped = {name: 0 for name in self.scalers}
        self.optimizer_attempts = {name: 0 for name in self.scalers}
        self.optimizer_nonfinite_skips = {name: 0 for name in self.scalers}
        self._amp_skipped_pending = {
            name: torch.zeros((), device=self.device, dtype=torch.int64) for name in self.scalers
        }

        self.amp_sync_stats = os.environ.get("PENLAB_AMP_SYNC_STATS") == "1"

        if cfg.shared_replay_pool_steps:
            from contactforge.learners.pooled_replay import GPUReplayPool

            if shared_learner is None:
                pool = GPUReplayPool(
                    cfg.shared_replay_pool_steps * env.num_envs // cfg.shared_replay_page_steps,
                    cfg.shared_replay_page_steps,
                    self.device,
                    num_joints=self.mdp.num_joints,
                    context_dim=self.mdp.context_dim,
                    num_actions=self.mdp.num_actions,
                    num_objects=getattr(self.mdp, 'num_objects', 1),
                    replace_fraction=cfg.shared_replay_replace_fraction,
                    min_pages=cfg.shared_replay_min_pages,
                    seed=cfg.seed,
                    contact_dim=getattr(self.mdp, "state_contact_dim", 20),
                    distance_dtype=cfg.replay_distance_dtype if cfg.wm_vertex_contact else None,
                )
            else:
                pool = shared_learner.buffer.pool
            self.buffer = pool.sequence(env.num_envs)
        else:
            self.buffer = ReplayBuffer(
                cfg.buffer_steps,
                env.num_envs,
                'cpu' if cfg.replay_active_group_only else (cfg.replay_device or self.device),
                num_joints=self.mdp.num_joints,
                context_dim=self.mdp.context_dim,
                sample_device=self.device,
                num_actions=self.mdp.num_actions,
                num_objects=getattr(self.mdp, "num_objects", 1),
                pin_memory=cfg.replay_pin_memory,
                contact_dim=getattr(self.mdp, "state_contact_dim", 20),
                distance_dtype=cfg.replay_distance_dtype if cfg.wm_vertex_contact else None,
            )

        self.history_steps = (cfg.hist - 1) * cfg.hist_stride + 1
        self.obs_hist = torch.zeros(
            env.num_envs, self.history_steps, self.mdp.obs_dim, device=self.device
        )
        self.err_floor = torch.cat(
            (
                torch.full((3,), cfg.wm_error_floor[0]),
                torch.full((3,), cfg.wm_error_floor[1]),
                torch.full((3,), cfg.wm_error_floor[2]),
                torch.full((3,), cfg.wm_error_floor[3]),
                torch.full((self.mdp.num_joints,), cfg.wm_error_floor[4]),
                torch.full((self.mdp.num_joints,), cfg.wm_error_floor[5]),
            )
        ).to(self.device)

        k = getattr(self.mdp, "num_objects", 1)
        if k > 1:
            self.err_floor = torch.cat((self.err_floor[:12].repeat(k), self.err_floor[12:]))

        self.iteration = 0
        self.sim_steps = 0
        self.wall_time = 0.0
        self.stats = _empty_stats()
        self.world_model_env = WorldModelEnv(self.mdp, self.wm, self.pi, self.cfg)

        self._wm_step_fn = self._compile(self.wm.step) if cfg.wm_full_graph else self.wm.step
        rollout = partial(wm_learner.rollout, self)
        self._wm_rollout_fn = rollout if cfg.wm_full_graph else self._compile(rollout)
        self._wm_err_fn = self._compile(partial(wm_learner.compute_loss, self))
        compile_policy = cfg.compile and cfg.compile_policy is not False
        self._collection_policy_fn = self._compile(self.pi, enabled=compile_policy)
        if cfg.compile and env.backend == 'warp':
            from contactforge.envs.collection_step import evaluate

            env._evaluation_fn = self._compile(partial(evaluate, env.mdp))
        self._reward_term_fn = self._compile(
            self.world_model_env.reward_term, enabled=compile_policy
        )
        self._critic_input_fn = self._compile(
            self.world_model_env.critic_input, enabled=compile_policy
        )
        with (self.log_dir / "args.json").open("w", encoding="utf-8") as stream:
            json.dump(asdict(cfg), stream, indent=2)
        precision = dict(
            amp=cfg.amp,
            network_compute=str(networks.AMP_DTYPE or torch.float32),
            parameters=str(next(self.pi.parameters()).dtype),
            state_arithmetic=str(self.obs_hist.dtype),
            simulation=str(env.qpos.dtype) if hasattr(env, "qpos") else None,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            gradient_scaling=self.scalers['pi'].is_enabled(),
        )
        (self.log_dir / "precision.json").write_text(json.dumps(precision, indent=2) + "\n")

    def _compile(self, function, *, enabled=None, dynamic=None):
        if not (self.cfg.compile if enabled is None else enabled):
            return function
        if self.device.type == "mps":
            return torch.compile(function, backend="aot_eager", dynamic=dynamic)
        return torch.compile(function, dynamic=dynamic)

    def _make_world_model(self) -> WorldModel:
        factory = getattr(self.mdp, "make_world_model", None)
        if factory is not None:
            hidden = self.cfg.test_hidden_dims or self.cfg.wm_hidden
            return factory(hidden)
        kwargs = {
            "num_joints": self.mdp.num_joints,
            "context_dim": self.mdp.context_dim,
        }
        if self.cfg.test_hidden_dims is not None:
            return WorldModel(hidden=self.cfg.test_hidden_dims, **kwargs)
        return WorldModel(hidden=self.cfg.wm_hidden, **kwargs)

    def _make_policy(self) -> nn.Module:
        return networks.make_policy(self.mdp, self.cfg)

    def _state_info(self) -> dict[str, torch.Tensor]:
        state = self.env.state
        if state is None:
            state = self.env.init_state()
        info: dict[str, torch.Tensor] = state.info[CONTACTFORGE_STATE_KEY]
        if self._bridged:
            info = {key: value.to(self.device) for key, value in info.items()}
        return info

    def _critic_input_dim(self) -> int:
        info = self._state_info()
        with torch.no_grad():
            features = self.mdp.critic_features(
                unflatten_state(
                    info["s"],
                    getattr(self.mdp, "num_objects", 1),
                    getattr(self.mdp, "state_contact_dim", 20),
                ),
                info["f"],
                self.mdp.normalize_context(info["xi"]),
            )
        return int(
            features.shape[-1]
            + self.mdp.goal_frame_dim * self.cfg.goal_frames
            + self.critic_condition_dim
        )

    @torch.no_grad()
    def collect(self, n_steps: int) -> None:
        if self.cfg.release_cuda_cache_before_collect and self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        for _ in range(n_steps):
            action = self.collection_action()
            if self._bridged:
                step_state = self.env.step(action.to(self.env_device))
            else:
                step_state = self.env.step(action)
            self.record_collection(step_state)

    @torch.no_grad()
    def collection_action(self):
        info = self._state_info()
        state = unflatten_state(
            info["s"],
            getattr(self.mdp, "num_objects", 1),
            getattr(self.mdp, "state_contact_dim", 20),
        )
        obs = self.mdp.add_noise(self.mdp.obs(state, info["a_prev"], info["xi"], info["f"]))
        fresh = info["ep_step"] == 0
        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), 1)
        self.obs_hist = torch.where(
            fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted
        )
        goal = self.mdp.goal(info["f"], self.cfg.goal_frames)
        self.pi.obs_norm.update(obs)
        self.pi.goal_norm.update(goal)
        action = self._collection_policy_fn(self.obs_hist[:, :: self.cfg.hist_stride], goal)
        action = action + self.cfg.action_noise * torch.randn_like(action)
        action = policy_action_to_control(self.mdp, action, info['f'])
        return action

    @torch.no_grad()
    def record_collection(self, step_state):
        transition = step_state.info[CONTACTFORGE_TRANSITION_KEY]
        if self._bridged:
            transition = {key: value.to(self.device) for key, value in transition.items()}
        self.buffer.add(transition)
        initial = unflatten_state(
            transition["s"],
            getattr(self.mdp, "num_objects", 1),
            getattr(self.mdp, "state_contact_dim", 20),
        )
        next_state = unflatten_state(
            transition["s1"],
            getattr(self.mdp, "num_objects", 1),
            getattr(self.mdp, "state_contact_dim", 20),
        )
        from contactforge.tasks.contact.vertices import world_model_state

        initial = world_model_state(self.mdp, initial)
        self.wm.in_norm.update(
            self.wm.inputs(
                initial,
                transition["a"],
                self.mdp.world_model_context(transition["xi"], transition["f"]),
            )
        )
        self.wm.out_norm.update(self.wm.targets(initial, next_state))
        self.sim_steps += self.env.num_envs
        self.stats["r"].append(transition["r"].mean() / self.mdp.max_step_reward)
        self.stats["reward_components"].append(step_state.info["reward_components"].to(self.device))
        if "ep_len" in transition:
            self.stats["ep_len"].append(transition["ep_len"].mean())
            self.stats["ep_ret"].append(transition["ep_ret_norm"].mean())
            self.stats["term"].append(transition["term"].float().sum())
            self.stats["done"].append(transition["done"].float().sum())

    def lr_at(self, iteration: int) -> float:
        if iteration >= self.cfg.lr_decay_iters:
            return self.cfg.lr * self.cfg.lr_min_ratio
        return self.cfg.lr * (
            self.cfg.lr_min_ratio
            + (1 - self.cfg.lr_min_ratio)
            * 0.5
            * (1 + math.cos(math.pi * iteration / self.cfg.lr_decay_iters))
        )

    def backward(self, loss, name):
        self.scalers[name].scale(loss).backward()

    def optimizer_step(self, name, optimizer, module, policy=False, *, grad_norm=None, finite=None):
        if name == 'wm' and self.cfg.wm_full_graph:
            from contactforge.learners.full_wm_graph import optimizer_step

            self.optimizer_attempts[name] += 1
            return optimizer_step(self)
        self.optimizer_attempts[name] += 1
        scaler = self.scalers[name]
        scaler.unscale_(optimizer)
        if grad_norm is None:
            grad_norm = clip_grad_norm(module.parameters(), self.cfg.grad_norm_clip)
            if policy:
                nn.utils.clip_grad_value_(module.parameters(), self.cfg.grad_value_clip)
        updated = False
        if scaler.is_enabled():
            if name == 'pi' and self.pi_avg is not None:
                updated = not any(
                    value.item()
                    for value in scaler._per_optimizer_states[id(optimizer)][
                        'found_inf_per_device'
                    ].values()
                )
            if self.amp_sync_stats:
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                self.amp_skipped[name] += int(scaler.get_scale() < previous_scale)
            else:
                scale = scaler._get_scale_async()
                if scale is None:
                    raise RuntimeError("AMP scale is uninitialized; call backward before step")
                previous_scale = scale.clone()
                scaler.step(optimizer)
                scaler.update()
                self._amp_skipped_pending[name].add_(scale < previous_scale)
        elif torch.isfinite(grad_norm) if finite is None else finite:
            optimizer.step()
            updated = True
        else:
            self.optimizer_nonfinite_skips[name] += 1
        if name == 'pi' and updated and self.pi_avg is not None:
            self.pi_avg.update_parameters(self.pi)
        return grad_norm

    def set_learning_rate(self, learning_rate):
        for optimizer in (self.opt_wm, self.opt_pi, self.opt_v):
            for group in optimizer.param_groups:
                if isinstance(group['lr'], torch.Tensor):
                    group['lr'].fill_(learning_rate)
                else:
                    group['lr'] = learning_rate

    def sync_amp_stats(self) -> dict[str, float | int]:
        if self.amp_sync_stats:
            return {
                key: value
                for name, scaler in self.scalers.items()
                for key, value in (
                    ("AMP/scale_" + name, scaler.get_scale()),
                    ("AMP/skipped_" + name, self.amp_skipped[name]),
                )
            }
        values = []
        for name, scaler in self.scalers.items():
            scale = scaler._get_scale_async() if scaler.is_enabled() else None
            if scale is None:
                scale = torch.tensor(scaler.get_scale(), device=self.device)
            values.extend((scale.to(torch.float64), self._amp_skipped_pending[name].double()))

        snapshot = torch.stack(values).detach().cpu().tolist()
        diagnostics = {}
        for index, name in enumerate(self.scalers):
            self.amp_skipped[name] += int(snapshot[2 * index + 1])
            self._amp_skipped_pending[name].zero_()
            diagnostics["AMP/scale_" + name] = snapshot[2 * index]
            diagnostics["AMP/skipped_" + name] = self.amp_skipped[name]
        return diagnostics

    def _checkpoint(self, include_optimizers: bool) -> dict[str, Any]:
        checkpoint = {
            "wm": self.wm.state_dict(),
            "pi": (
                self.pi_avg.module
                if self.pi_avg is not None and self.pi_avg.n_averaged > 0
                else self.pi
            ).state_dict(),
            "iteration": self.iteration,
            "wall_time": self.wall_time,
            "sim_steps": self.sim_steps,
            "args": asdict(self.cfg),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.pi_avg is not None:
            checkpoint['pi_live'] = self.pi.state_dict()
            checkpoint['pi_avg'] = self.pi_avg.state_dict()
        if self.cfg.wm_full_graph:
            checkpoint['wm_full_graph_skips'] = int(self._wm_full_graph_skips.item())
        contract = getattr(getattr(self, "mdp", None), "checkpoint_contract", None)
        if contract is not None:
            checkpoint["task_contract"] = contract()
        if getattr(self.mdp, 'evaluation_state', None) is not None:
            checkpoint['evaluation'] = self.mdp.evaluation_state.state_dict()
        if hasattr(self.mdp, 'motions'):
            checkpoint['motions'] = self.mdp.motions.metadata
            checkpoint['action_reference'] = self.mdp.control.default_q.cpu().tolist()
        if getattr(self.mdp, 'position_curriculum', None) is not None:
            checkpoint['position_failure_threshold_m'] = float(
                self.mdp.position_curriculum.threshold
            )
        if include_optimizers:
            self.sync_amp_stats()
            checkpoint.update(
                {
                    "critic": self.critic.state_dict(),
                    "opt_wm": self.opt_wm.state_dict(),
                    "opt_pi": self.opt_pi.state_dict(),
                    "opt_v": self.opt_v.state_dict(),
                    "amp_scalers": {
                        name: scaler.state_dict() for name, scaler in self.scalers.items()
                    },
                    "amp_skipped": dict(self.amp_skipped),
                    "optimizer_attempts": dict(self.optimizer_attempts),
                    "optimizer_nonfinite_skips": dict(self.optimizer_nonfinite_skips),
                }
            )
        return checkpoint

    def restore_checkpoint(self, checkpoint, *, restore_wm=True):
        self._wm_full_graph_runner = None
        required = {"critic", "opt_pi", "opt_v"} | ({"wm", "opt_wm"} if restore_wm else set())
        missing = sorted(required - checkpoint.keys())
        if missing:
            raise ValueError(
                f"ContactForge resume requires a full last.pt checkpoint; missing {missing}"
            )
        validate = getattr(getattr(self, "mdp", None), "validate_checkpoint", None)
        if validate is not None:
            validate(checkpoint)
        if getattr(self.mdp, "evaluation_state", None) is not None:
            self.mdp.evaluation_state.load_state_dict(checkpoint.get("evaluation", {}))
            self.sync_evaluation_state()
        if restore_wm:
            self.wm.load_state_dict(checkpoint["wm"])
            for part in getattr(self.wm, "parts", (self.wm,)):
                part.control.load_state_dict(self.mdp.control.state_dict())
        self.pi.load_state_dict(checkpoint.get('pi_live', checkpoint['pi']))
        if self.pi_avg is not None:
            if 'pi_avg' in checkpoint:
                self.pi_avg.load_state_dict(checkpoint['pi_avg'])
            else:
                self.pi_avg.update_parameters(self.pi)
        self.restore_critic(checkpoint)
        if restore_wm:
            self.opt_wm.load_state_dict(checkpoint["opt_wm"])
        self.opt_pi.load_state_dict(checkpoint["opt_pi"])
        optimizers = [(self.opt_pi, self.cfg.pi_betas), (self.opt_v, self.cfg.critic_betas)]
        if restore_wm:
            optimizers.append((self.opt_wm, self.cfg.wm_betas))
        for optimizer, betas in optimizers:
            for group in optimizer.param_groups:
                group.update(lr=self.cfg.lr, betas=tuple(betas), eps=self.cfg.optimizer_eps)
        if restore_wm:
            from contactforge.learners.full_wm_graph import restore_optimizer_mode

            restore_optimizer_mode(self, checkpoint.get('wm_full_graph_skips', 0))
        for name, scaler in self.scalers.items():
            if name == 'wm' and not restore_wm:
                continue
            state = checkpoint.get("amp_scalers", {}).get(name)
            if state and scaler.is_enabled():
                scaler.load_state_dict(state)
        self.amp_skipped.update(checkpoint.get("amp_skipped", {}))
        for name, optimizer in (('wm', self.opt_wm), ('pi', self.opt_pi), ('v', self.opt_v)):
            steps = max(
                (int(value.get('step', 0)) for value in optimizer.state.values()), default=0
            )
            self.optimizer_attempts[name] = checkpoint.get('optimizer_attempts', {}).get(
                name, steps + self.amp_skipped[name]
            )
            self.optimizer_nonfinite_skips[name] = checkpoint.get(
                'optimizer_nonfinite_skips', {}
            ).get(name, 0)
        for pending in self._amp_skipped_pending.values():
            pending.zero_()
        self.iteration = checkpoint["iteration"]
        self.set_training_iteration(self.iteration)
        self.wall_time = checkpoint["wall_time"]
        self.sim_steps = checkpoint["sim_steps"]

    def restore_critic(self, checkpoint):
        from copy import deepcopy

        state = dict(checkpoint['critic'])
        optimizer = checkpoint['opt_v']
        weight = state['net.0.weight']
        if 'curriculum' in checkpoint and weight.shape[1] == self.critic.net[0].in_features + 7:
            start = self.critic.net[0].in_features - self.critic_condition_dim
            keep = torch.cat(
                (
                    torch.arange(start, device=weight.device),
                    torch.arange(start + 7, weight.shape[1], device=weight.device),
                )
            )
            state['net.0.weight'] = weight.index_select(1, keep)
            optimizer = deepcopy(optimizer)
            parameter = optimizer['param_groups'][0]['params'][0]
            for key, value in optimizer['state'].get(parameter, {}).items():
                if isinstance(value, torch.Tensor) and value.shape == weight.shape:
                    optimizer['state'][parameter][key] = value.index_select(
                        1, keep.to(value.device)
                    )
        self.critic.load_state_dict(state)
        self.opt_v.load_state_dict(optimizer)

    def sync_evaluation_state(self):
        if self.env.mdp is not self.mdp:
            self.env.mdp.evaluation_state.load_state_dict(self.mdp.evaluation_state.state_dict())

    def set_training_iteration(self, iteration):
        tasks = [self.mdp]
        if self.env.mdp is not self.mdp:
            tasks.append(self.env.mdp)
        for task in tasks:
            update = getattr(task, 'set_training_iteration', None)
            if update is not None:
                update(iteration)


__all__ = ["LearningConfig", "SequenceLearner"]
