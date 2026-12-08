from copy import deepcopy
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import time

import torch

from contactforge.data.motion_library import discover_motions, same_surfaces
from contactforge.learners import wm_learner
from contactforge.learners.shared_replay import sample_balanced_windows
from contactforge.learners.sequence_learner import _empty_stats
from contactforge.tasks.rewards import REWARD_FIELDS
from contactforge.runners.wm_checkpoint import (
    SHARED_CHECKPOINT_FORMAT,
    atomic_save,
    restore_world_model,
    world_model_checkpoint,
    world_model_contract,
)
from contactforge.utils.logger import ContactForgeLogger
from contactforge.utils.torch_ops import scalar_mean, scalars_to_host


def sequence_plan(plan, name, directory, destination):
    reference = destination / 'reference'
    reference.mkdir(parents=True, exist_ok=True)
    canonical = {m['name']: m['canonical'] for m in plan.get('motions', [])}
    motion = dict(
        name=name,
        path=str(directory.resolve()),
        canonical=canonical.get(name, str(directory.resolve())),
    )
    (reference / 'motions.json').write_text(json.dumps(dict(motions=[motion]), indent=2) + '\n')
    child = deepcopy(plan)
    child.update(
        data_dir=str(reference.resolve()),
        canonical_data=motion['canonical'],
        motions=[motion],
        checkpoint=None,
        name=name,
    )
    child['training'] = dict(mode='per_sequence', sequence=name, sequences=None, wm_checkpoint=None)
    return child


def evaluate_shared(plan, checkpoint, output, **options):
    from contactforge.runners.evaluation import evaluate

    output = Path(output)
    entries = dict(discover_motions(plan['data_dir']))
    missing = checkpoint['sequences'].keys() - entries.keys()
    if missing:
        raise ValueError(f'Missing evaluation sequences: {sorted(missing)}')
    reports = {}
    for name, state in checkpoint['sequences'].items():
        destination = output / hashlib.sha256(name.encode()).hexdigest()[:16]
        child = sequence_plan(plan, name, entries[name], destination)
        reports[name] = evaluate(child, None, destination, checkpoint_data=state, **options)
    report = dict(training_mode='shared_wm', iteration=checkpoint['iteration'], motions=reports)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


class SharedWMRunner:
    def __init__(self, sequences, output):
        if not sequences:
            raise ValueError('Shared WM requires at least one sequence')
        self.sequences = dict(sequences)
        self.owner = next(iter(self.sequences.values()))
        self.cfg = self.owner.cfg
        self.wm, self.opt_wm = self.owner.wm, self.owner.opt_wm
        self.log_dir = Path(output)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.iteration, self.wall_time, self.step_accumulator = 0, 0.0, 0.0
        self.training_schedule = dict(pretrained=False, policy_warmup_iterations=0)
        self.policy_groups = {}
        self.policy_kernels = {}
        if self.cfg.collection_lanes not in (1, 2):
            raise ValueError('collection_lanes must be 1 or 2')
        if self.cfg.collection_lanes == 2 and not self.cfg.shared_replay_pool_steps:
            raise ValueError('Two-lane collection requires the shared replay pool')
        if self.cfg.policy_group_size < 1:
            raise ValueError("policy_group_size must be positive")
        if self.cfg.wm_batch < 1 or self.cfg.wm_batches < 1:
            raise ValueError('wm_batch and wm_batches must be positive')
        contract = world_model_contract(self.owner)
        for learner in self.sequences.values():
            if learner.wm is not self.wm or learner.opt_wm is not self.opt_wm:
                raise ValueError('All sequence learners must reference the same WM and optimizer')
            if world_model_contract(learner) != contract:
                raise ValueError(
                    'Shared WM requires matching table positions, dynamics and state/action conventions; training does not transform dataset heights'
                )
            if learner.buffer.T < max(learner.history_steps, self.cfg.wm_window):
                raise ValueError('Sequence buffer must hold a complete history and WM window')
            first_parts = getattr(self.owner.mdp, 'objects', [self.owner.mdp])
            other_parts = getattr(learner.mdp, 'objects', [learner.mdp])
            for first, other in zip(first_parts, other_parts):
                if not self.cfg.wm_object_conditioning and not same_surfaces(
                    first.data_dir, other.data_dir
                ):
                    raise ValueError('Sequences must use the same contact surfaces')

    @classmethod
    def from_plan(cls, plan, output):
        from contactforge.runners.build import make_learner

        plan = deepcopy(plan)
        prior = None
        source = plan.get('checkpoint') or plan['training'].get('wm_checkpoint')
        if source:
            from contactforge.runners.wm_checkpoint import read_world_model
            from contactforge.tasks.robot.control import checkpoint_action_reference

            prior = read_world_model(source)
            plan['action_reference'] = checkpoint_action_reference(prior)
            if plan['action_reference'] is None:
                raise ValueError('WM checkpoint has no action coordinate origin')
        if plan['training'].get('wm_checkpoint') and not plan.get('checkpoint'):
            plan['learner']['wm_only_iters'] = 0
        output = Path(output)
        entries = discover_motions(plan['data_dir'])
        selected = plan['training'].get('sequences')
        if selected is not None:
            by_name = dict(entries)
            missing = set(selected) - by_name.keys()
            if missing:
                raise ValueError(f'Unknown shared-WM sequences: {sorted(missing)}')
            entries = [(name, by_name[name]) for name in selected]
        learners, manifest = {}, []
        from contactforge.envs.warp_pool import WarpScenePool

        warp_pool = WarpScenePool() if plan['learner'].get('pool_physics', False) else None
        owner = None
        for index, (name, directory) in enumerate(entries):
            key = hashlib.sha256(name.encode()).hexdigest()[:16]
            destination = output / 'sequences' / key
            child = sequence_plan(plan, name, directory, destination)
            child['learner']['seed'] += index
            (destination / 'resolved.json').write_text(json.dumps(child, indent=2) + '\n')
            learner = make_learner(child, destination, shared_learner=owner, warp_pool=warp_pool)
            owner = owner or learner
            learners[name] = learner
            manifest.append(dict(sequence=name, directory=str(destination.resolve())))
            if (index + 1) % 16 == 0 or index + 1 == len(entries):
                print(
                    f'Initialized {index + 1}/{len(entries)} independent policies; '
                    f'{len(warp_pool.scenes) if warp_pool else index + 1} physics allocations',
                    flush=True,
                )
        runner = cls(learners, output)
        runner.async_evaluation_settings = plan.get('async_evaluation', {})
        runner.eval_every = plan['evaluation']['eval_every']
        runner.required_successes = plan['evaluation']['early_stop_successes']
        organization = dict(
            world_models=1,
            independent_policies=len(learners),
            policy_groups=runner.sequence_groups(),
            physics_allocations=len(warp_pool.scenes) if warp_pool else len(learners),
        )
        (output / 'organization.json').write_text(json.dumps(organization, indent=2) + '\n')
        checkpoint = plan['training'].get('wm_checkpoint')
        if checkpoint and not plan.get('checkpoint'):
            restore_world_model(runner.owner, prior, restore_optimizer=False)
            runner.training_schedule = dict(
                pretrained=True,
                policy_warmup_iterations=plan['training'].get('policy_warmup_iterations', 100),
            )
            (output / 'initialization.json').write_text(
                json.dumps(
                    dict(
                        source_checkpoint=str(Path(checkpoint).resolve()),
                        source_iteration=prior.get('iteration'),
                        training_schedule=runner.training_schedule,
                        new_policy_critic=True,
                        restored_wm_optimizer=False,
                        action_reference=plan['action_reference'],
                    ),
                    indent=2,
                )
                + '\n'
            )
        (output / 'sequences.json').write_text(json.dumps(manifest, indent=2) + '\n')
        return runner

    def policy_warmup(self):
        schedule = getattr(self, 'training_schedule', {})
        return bool(
            schedule.get('pretrained') and self.iteration < schedule['policy_warmup_iterations']
        )

    def wm_update(self):
        batch = sample_balanced_windows(self.sequences, self.cfg.wm_batch, self.cfg.wm_window)
        result = wm_learner.update(self.owner, batch)

        self.opt_wm.zero_grad(set_to_none=True)
        return result

    def sequence_groups(self):
        layouts = {}
        for name, learner in self.sequences.items():
            key = self.policy_layout(learner)
            layouts.setdefault(key, []).append(name)
        return [
            names[offset : offset + self.cfg.policy_group_size]
            for names in layouts.values()
            for offset in range(0, len(names), self.cfg.policy_group_size)
        ]

    @staticmethod
    def policy_layout(learner):
        return tuple(
            (name, tuple(value.shape))
            for module in (learner.pi, learner.critic)
            for name, value in module.state_dict().items()
        )

    def activate_replays(self, names):
        if self.cfg.shared_replay_pool_steps or not self.cfg.replay_active_group_only:
            return
        active = set(names)

        for name, learner in self.sequences.items():
            if name not in active:
                learner.buffer.to('cpu')
        for name in names:
            learner = self.sequences[name]
            learner.buffer.to(learner.cfg.replay_device or learner.device)

    def collection_learners(self):
        for names in self.sequence_groups():
            self.activate_replays(names)
            yield from (self.sequences[name] for name in names)

    def collect_steps(self, steps):
        if self.cfg.collection_lanes == 1:
            for learner in self.collection_learners():
                learner.collect(steps)
        else:
            from contactforge.learners.parallel_collection import collect

            collect(list(self.collection_learners()), steps, self.cfg.collection_lanes)

    def fill_replay(self):
        def missing(learner):
            required = max(learner.history_steps, self.cfg.wm_window, self.cfg.warmup_steps)
            return max(0, required - learner.buffer.size)

        if self.cfg.collection_lanes == 1:
            for learner in self.collection_learners():
                if steps := missing(learner):
                    learner.collect(steps)
        else:
            from contactforge.learners.parallel_collection import collect

            groups = {}
            for learner in self.sequences.values():
                if steps := missing(learner):
                    groups.setdefault(steps, []).append(learner)
            for steps, learners in groups.items():
                collect(learners, steps, self.cfg.collection_lanes)
        for learner in self.sequences.values():
            learner.stats = _empty_stats()

    def policy_group_update(self, names):
        from contactforge.learners.grouped_policy import PolicyGroup

        self.activate_replays(names)
        key = tuple(names)
        if key not in self.policy_groups:
            self.policy_groups[key] = PolicyGroup(
                [self.sequences[name] for name in key],
                self.policy_kernels.setdefault(self.policy_layout(self.sequences[key[0]]), {}),
            )
        return dict(zip(key, self.policy_groups[key].update()))

    def save(self, path=None):
        world_model = world_model_checkpoint(self.owner)
        sequences = {}
        for name, learner in self.sequences.items():
            state = learner._checkpoint(include_optimizers=True)
            state.pop('wm')
            state.pop('opt_wm')
            sequences[name] = state
        checkpoint = dict(
            format=SHARED_CHECKPOINT_FORMAT,
            world_model=world_model,
            training_schedule=self.training_schedule,
            sequences=sequences,
            args=asdict(self.cfg),
            iteration=self.iteration,
            wall_time=self.wall_time,
            step_accumulator=self.step_accumulator,
            rng_state=torch.get_rng_state(),
            cuda_rng_state=(
                torch.cuda.get_rng_state(self.owner.device)
                if self.owner.device.type == 'cuda'
                else None
            ),
        )
        if getattr(self, 'async_evaluator', None) is not None:
            checkpoint['async_evaluation'] = self.async_evaluator.state_dict()
        destination = atomic_save(checkpoint, path or self.log_dir / 'last.pt')
        atomic_save(world_model, self.log_dir / 'world_model.pt')
        wm_path = self.log_dir / 'wm_history' / f'world_model_{self.iteration:06d}.pt'
        atomic_save(world_model, wm_path)
        for learner in self.sequences.values():
            policy = learner._checkpoint(include_optimizers=False)
            policy.pop('wm')
            policy['shared_world_model'] = str(wm_path.resolve())
            atomic_save(policy, learner.log_dir / 'last.pt')
            if getattr(self, 'async_evaluator', None) is not None or getattr(
                learner, 'saving', {}
            ).get('numbered_checkpoints', True):
                atomic_save(policy, learner.log_dir / f'ckpt_{self.iteration:06d}.pt')
        return destination

    def load(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('format') != SHARED_CHECKPOINT_FORMAT:
            raise ValueError('Shared-WM resume requires a shared-run last.pt')
        if list(checkpoint['sequences']) != list(self.sequences):
            raise ValueError('Resume requires the same ordered sequence list')
        for name, learner in self.sequences.items():
            state = checkpoint['sequences'][name]
            old = [(m['name'], m['reference_sha256']) for m in state['motions']]
            new = [(m['name'], m['reference_sha256']) for m in learner.mdp.motions.metadata]
            if old != new:
                raise ValueError(f'Reference changed for sequence {name}')
            learner.restore_checkpoint(state, restore_wm=False)
        restore_world_model(self.owner, checkpoint['world_model'])
        if self.cfg.wm_full_graph:
            for learner in self.sequences.values():
                learner._wm_full_graph_skips = self.owner._wm_full_graph_skips
        self.training_schedule = checkpoint.get(
            'training_schedule', dict(pretrained=False, policy_warmup_iterations=0)
        )
        for learner in self.sequences.values():
            learner.cfg.wm_only_iters = checkpoint['args']['wm_only_iters']
        self.iteration = checkpoint['iteration']
        self._async_resume_state = checkpoint.get('async_evaluation')
        self.wall_time = checkpoint['wall_time']
        self.step_accumulator = checkpoint['step_accumulator']
        torch.set_rng_state(checkpoint['rng_state'])
        if self.owner.device.type == 'cuda' and checkpoint['cuda_rng_state'] is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'], self.owner.device)

    @staticmethod
    def _write_metrics(learner, metrics, phase):
        if getattr(learner, 'saving', {}).get('task_metrics', True):
            with (learner.log_dir / 'task_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(metrics, phase=phase)) + '\n')
        if getattr(learner, 'saving', {}).get('train_csv', True):
            path = learner.log_dir / 'train_log.csv'
            if path.is_file() and not getattr(learner, '_csv_columns_checked', False):
                with path.open(newline='') as stream:
                    reader = csv.DictReader(stream)
                    fields, rows = reader.fieldnames, list(reader)
                if fields != list(metrics):
                    with path.open('w', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(metrics))
                        writer.writeheader()
                        writer.writerows(rows)
            learner._csv_columns_checked = True
            with path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(metrics))
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(metrics)

    def _update_models(self, iteration, policy_warmup):
        wm_loss, wm_error = None, None
        if not policy_warmup:
            for _ in range(self.cfg.wm_batches):
                wm_loss, wm_error = self.wm_update()
        grouped_metrics = {}
        if iteration >= self.cfg.wm_only_iters:
            groups = self.sequence_groups()
            if self.cfg.replay_active_group_only:
                groups.reverse()
            for names in groups:
                self.activate_replays(names)
                grouped_metrics.update(self.policy_group_update(names))
        return wm_loss, wm_error, grouped_metrics

    def _finish_iteration(
        self, iteration, started, policy_warmup, wm_loss, wm_error, grouped_metrics
    ):
        phase = (
            'policy_warmup'
            if policy_warmup
            else ('wm_warmup' if iteration < self.cfg.wm_only_iters else 'joint')
        )
        metrics, stop_reasons = {}, []
        for name, learner in self.sequences.items():
            policy_metrics = dict.fromkeys(
                ('pi_loss', 'v_loss', 'imag_rew', 'pi_gradnorm', 'imag_survival')
            )
            if iteration >= learner.cfg.wm_only_iters:
                policy_metrics.update(zip(policy_metrics, grouped_metrics[name]))
            learner.iteration = iteration + 1
            learner.wall_time = time.time() - started
            evaluator = learner.training_evaluator
            stop_reasons.append(
                evaluator(learner)
                if evaluator is not None and self.async_evaluator is None
                else None
            )
            components = learner.stats["reward_components"]
            rewards = (
                dict(zip(REWARD_FIELDS, torch.stack(components).mean(0).unbind()))
                if components
                else {}
            )
            metrics[name] = scalars_to_host(
                dict(
                    iteration=learner.iteration,
                    wm_loss=wm_loss,
                    wm_err8=wm_error,
                    sim_rew=scalar_mean(learner.stats['r']) if learner.stats['r'] else None,
                    **policy_metrics,
                    **{key: rewards.get(key) for key in REWARD_FIELDS},
                )
            )
            self._write_metrics(learner, metrics[name], phase)
            learner.stats = _empty_stats()
        if self.cfg.shared_replay_pool_steps:
            report = self.owner.buffer.pool.report()
            report['policy_sources'] = {
                name: r.buffer.last_policy_sources for name, r in self.sequences.items()
            }
            (self.log_dir / 'replay_pool.json').write_text(json.dumps(report, indent=2) + '\n')
        return metrics, all(reason is not None for reason in stop_reasons)

    def _create_logger(self):
        schedule = getattr(self, 'training_schedule', {})
        warmup_iterations = (
            schedule.get('policy_warmup_iterations', 0)
            if schedule.get('pretrained')
            else self.cfg.wm_only_iters
        )
        return ContactForgeLogger(
            env_name=(
                f'SharedWM/{len(self.sequences)} sequences'
                if len(self.sequences) > 1
                else 'SingleSequence'
            ),
            backend=self.owner.backend,
            max_iterations=self.cfg.iterations,
            wm_only_iters=warmup_iterations,
            warmup_label='Policy-only (frozen WM)' if schedule.get('pretrained') else 'WM-only',
            start_iteration=self.iteration,
            num_envs=sum(r.env.num_envs for r in self.sequences.values()),
            log_dir=str(self.log_dir),
            log_backend=self.cfg.log_backend,
        )

    def _log_iteration(self, logger, metrics, learning_rate, collect_steps, tick, learn_started):
        means = {}
        for key in (
            'wm_loss',
            'wm_err8',
            'pi_loss',
            'v_loss',
            'imag_rew',
            'pi_gradnorm',
            'imag_survival',
            'sim_rew',
        ):
            values = [m[key] for m in metrics.values() if m[key] is not None]
            means[key] = sum(values) / len(values) if values else None
        logger.log_step(
            self.iteration,
            **means,
            lr=learning_rate,
            iter_sim_steps=collect_steps * sum(r.env.num_envs for r in self.sequences.values()),
            collect_time=learn_started - tick,
            learn_time=time.time() - learn_started,
            iteration_time=time.time() - tick,
            extra_scalars={
                **{
                    f'Sequences/{name}/{key}': value
                    for name, row in metrics.items()
                    for key, value in row.items()
                    if value is not None
                },
                **{
                    f'Reward/{key}': sum(row[key] for row in metrics.values()) / len(metrics)
                    for key in REWARD_FIELDS
                    if all(row[key] is not None for row in metrics.values())
                },
            },
        )

    def train(self, resume=None):
        if resume is not None:
            self.load(resume)
        manager = None
        if getattr(self, 'async_evaluation_settings', {}).get('enabled', False):
            from contactforge.runners.async_evaluation import AsyncEvaluation

            manager = AsyncEvaluation(
                self.log_dir,
                self.async_evaluation_settings,
                self.eval_every,
                self.required_successes,
                resume_iteration=self.iteration,
                resume_state=getattr(self, '_async_resume_state', None),
            )
        self.async_evaluator = manager
        logger = self._create_logger()
        logger.start(
            status=(
                'Policy warmup: reference starts; frozen WM; no simulator collection'
                if self.policy_warmup()
                else 'Filling sequence replay...'
            )
        )
        early_stopped = manager.poll() if manager is not None else False
        try:
            replay_ready = False
            if not early_stopped and not self.policy_warmup():
                self.fill_replay()
                replay_ready = True
            logger.start_training_timer()
            started = time.time() - self.wall_time
            for iteration in range(self.iteration, self.cfg.iterations):
                if early_stopped or (manager is not None and manager.poll()):
                    early_stopped = True
                    break
                tick = time.time()
                learning_rate = self.owner.lr_at(iteration)
                self.owner.set_learning_rate(learning_rate)
                policy_warmup = self.policy_warmup()
                collect_steps = 0
                if not policy_warmup:
                    if not replay_ready:
                        logger.log_status(
                            'Policy warmup complete: collecting real replay for joint updates'
                        )
                        for learner in self.sequences.values():
                            learner.env.reset()
                            learner.obs_hist.zero_()
                            if hasattr(learner, '_policy_warmup_reference'):
                                del learner._policy_warmup_reference
                        self.fill_replay()
                        replay_ready = True
                    self.step_accumulator += 1 / self.cfg.utd
                    collect_steps = int(self.step_accumulator)
                    self.step_accumulator -= collect_steps
                for learner in self.collection_learners():
                    learner.reference_policy_warmup = policy_warmup
                    learner.set_training_iteration(iteration + 1)
                    for optimizer in (learner.opt_pi, learner.opt_v):
                        for group in optimizer.param_groups:
                            group['lr'] = learner.lr_at(iteration)
                if not policy_warmup:
                    self.collect_steps(collect_steps)
                learn_started = time.time()
                wm_loss, wm_error, grouped_metrics = self._update_models(iteration, policy_warmup)
                metrics, synchronously_stopped = self._finish_iteration(
                    iteration, started, policy_warmup, wm_loss, wm_error, grouped_metrics
                )
                self.iteration = iteration + 1
                self.wall_time = time.time() - started
                early_stopped = manager.poll() if manager is not None else synchronously_stopped
                self._log_iteration(
                    logger, metrics, learning_rate, collect_steps, tick, learn_started
                )
                if (
                    early_stopped
                    or self.iteration % self.cfg.ckpt_every == 0
                    or self.iteration in (self.cfg.wm_only_iters, self.cfg.iterations)
                ):
                    logger.log_save(str(self.save()))
                    if (
                        manager is not None
                        and not early_stopped
                        and self.iteration % self.eval_every == 0
                    ):
                        manager.submit(self.iteration, self.sequences)
                if early_stopped:
                    break
            if manager is not None and not early_stopped and self.iteration >= self.cfg.iterations:
                early_stopped = manager.drain()

            self.save()
            selected = {}
            for name, learner in self.sequences.items():
                evaluator = learner.training_evaluator
                selected[name] = (
                    evaluator.finalize(learner) if evaluator is not None and manager is None else {}
                )
            logger.finish()
            return dict(
                completed=self.iteration >= self.cfg.iterations or early_stopped,
                iteration_target_reached=self.iteration >= self.cfg.iterations,
                early_stopped=early_stopped,
                iteration=self.iteration,
                wall_time=self.wall_time,
                evaluation=manager.summary() if manager is not None else None,
                sim_steps=sum(r.sim_steps for r in self.sequences.values()),
                world_model=str((self.log_dir / 'world_model.pt').resolve()),
                sequences=selected,
            )
        finally:
            if manager is not None:
                manager.close()
            logger.close()
