from collections import deque
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import time
import traceback


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def evaluate_job(job, session):
    import torch
    from contactforge.runners.evaluation import evaluate

    plan = json.loads(Path(job['plan']).read_text())
    plan['runtime'].update(device='cuda:0', backend='warp')

    if session.get('sequence') != job['name']:
        session.clear()
    session['sequence'] = job['name']
    checkpoint = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
    if checkpoint['iteration'] != job['iteration']:
        raise ValueError('Evaluation checkpoint iteration does not match the queued snapshot')
    report = evaluate(
        plan,
        job['checkpoint'],
        job['output'],
        start_seconds=0,
        failure_tail_seconds=0,
        score_rewards=False,
        checkpoint_data=checkpoint,
        session=session,
    )
    reports = report.get('motions') or {job['name']: report}
    return reports[job['name']]


def worker(index, gpu, threads, inbox, outbox, log_path, evaluator):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(threads)
    os.environ['MKL_NUM_THREADS'] = str(threads)

    with open(log_path, 'a', buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        import torch

        torch.set_num_threads(threads)
        cache = (
            Path(
                os.environ.get(
                    'HAND_MIMIC_CACHE_ROOT', f'/var/tmp/hand_mimic_compile_{os.getuid()}'
                )
            )
            / 'evaluation'
            / f'gpu{gpu}'
            / f'worker{index}'
        )
        cache.mkdir(parents=True, exist_ok=True)
        for variable, name in [
            ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
            ('TRITON_CACHE_DIR', 'triton'),
            ('WARP_CACHE_PATH', 'warp'),
        ]:
            folder = cache / name
            folder.mkdir(exist_ok=True)
            os.environ[variable] = str(folder)
        import warp as wp

        wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
        session = {}
        while True:
            job = inbox.get()
            if job is None:
                return
            try:
                report = evaluator(job, session)
                result = dict(iteration=job['iteration'], name=job['name'], report=report)
            except Exception:
                result = dict(
                    iteration=job['iteration'], name=job['name'], error=traceback.format_exc()
                )
                print(result['error'], flush=True)
            write_json(job['result'], result)
            outbox.put((index, result))


class AsyncEvaluation:
    def __init__(
        self,
        directory,
        settings,
        every,
        required,
        *,
        resume_state=None,
        resume_iteration=0,
        evaluator=evaluate_job,
    ):
        self.settings = settings
        self.every, self.required = every, required
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.directory = Path(directory) / 'async_evaluation' / stamp
        self.directory.mkdir(parents=True)
        self.training_directory = Path(directory)
        write_json(
            self.directory / 'settings.json',
            dict(settings, eval_every=every, required_successes=required),
        )
        self.rounds, self.waiting, self.busy = {}, deque(), {}
        self.history = []
        self.streak = 0
        self.stop_iteration = None
        self.context = mp.get_context('spawn')
        self.outbox = self.context.Queue()
        self.inboxes, self.processes = [], []
        self.evaluator = evaluator
        self.closed = False
        self.gpus = [str(gpu) for gpu in settings['gpus']]
        self.worker_count = len(self.gpus) * settings['workers_per_gpu']

        if resume_state:
            old = Path(resume_state['directory'])
            for path in sorted((old / 'requests').glob('*.json')):
                request = json.loads(path.read_text())
                if request['iteration'] > resume_iteration:
                    continue
                if request['iteration'] % every:
                    continue
                previous = {}
                for job in request['jobs']:
                    result = Path(job['result'])
                    if result.exists():
                        previous[job['name']] = json.loads(result.read_text())
                self._register(request['iteration'], request['jobs'], previous)
            self._consume()
        self._status()

    def _start(self):
        if self.processes or not self.waiting or self.stop_iteration is not None:
            return
        for index in range(self.worker_count):
            inbox = self.context.Queue()
            process = self.context.Process(
                target=worker,
                args=(
                    index,
                    self.gpus[index % len(self.gpus)],
                    self.settings['threads_per_worker'],
                    inbox,
                    self.outbox,
                    str(self.directory / f'worker_{index}.log'),
                    self.evaluator,
                ),
                daemon=True,
            )
            process.start()
            self.inboxes.append(inbox)
            self.processes.append(process)

    def _register(self, iteration, jobs, previous=None):
        previous = previous or {}
        round_state = dict(jobs=[], results={})
        for index, item in enumerate(jobs):
            job = dict(
                item,
                iteration=iteration,
                output=str(self.directory / f'iter_{iteration:06d}' / f'sequence_{index:04d}'),
                result=str(self.directory / 'reports' / f'{iteration:06d}_{index:04d}.json'),
            )
            round_state['jobs'].append(job)
            if job['name'] in previous:
                result = previous[job['name']]
                round_state['results'][job['name']] = result
                write_json(job['result'], result)
            else:
                self.waiting.append(job)
        self.rounds[iteration] = round_state
        write_json(
            self.directory / 'requests' / f'{iteration:06d}.json',
            dict(iteration=iteration, jobs=round_state['jobs']),
        )

    def submit(self, iteration, sequences):
        if iteration in self.rounds or any(row['iteration'] == iteration for row in self.history):
            return
        jobs = []
        for name, learner in sequences.items():
            checkpoint = learner.log_dir / f'ckpt_{iteration:06d}.pt'
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            jobs.append(
                dict(
                    name=name,
                    plan=str(learner.log_dir / 'resolved.json'),
                    checkpoint=str(checkpoint.resolve()),
                )
            )
        self._register(iteration, jobs)
        self.poll()
        print(
            f'[ContactForge evaluation] queued checkpoint {iteration}; training continues',
            flush=True,
        )

    @staticmethod
    def successful(result):
        report = result.get('report', {})
        return bool(
            report.get('success')
            and report.get('start_frame') == 0
            and report.get('reached_reference_end')
            and report.get('reset_count') == 0
        )

    def _consume(self):
        for iteration in sorted(list(self.rounds)):
            state = self.rounds[iteration]
            if len(state['results']) != len(state['jobs']):
                break
            success_count = sum(self.successful(result) for result in state['results'].values())
            complete = success_count == len(state['jobs'])
            consecutive = (
                not self.history or iteration == self.history[-1]['iteration'] + self.every
            )
            self.streak = (self.streak + 1 if consecutive else 1) if complete else 0
            row = dict(
                iteration=iteration,
                success=complete,
                successful_sequences=success_count,
                sequences=len(state['jobs']),
                consecutive_successes=self.streak,
                errors={
                    name: result['error']
                    for name, result in state['results'].items()
                    if 'error' in result
                },
            )
            self.history.append(row)
            with (self.directory / 'evaluations.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print(
                f'[ContactForge evaluation] checkpoint {iteration}: {success_count}/{len(state["jobs"])}; '
                f'consecutive full-set successes {self.streak}/{self.required}',
                flush=True,
            )
            if row['errors']:
                print(
                    f'[ContactForge evaluation] worker errors recorded in {self.directory}',
                    flush=True,
                )
            if self.required and self.streak >= self.required:
                self.stop_iteration = iteration
                write_json(
                    self.directory / 'successful_checkpoint.json',
                    dict(
                        iteration=iteration,
                        world_model=str(
                            self.training_directory
                            / 'wm_history'
                            / f'world_model_{iteration:06d}.pt'
                        ),
                        policies={job['name']: job['checkpoint'] for job in state['jobs']},
                    ),
                )
            del self.rounds[iteration]
            if self.stop_iteration is not None:
                break

    def poll(self):
        if self.stop_iteration is not None:
            return True
        while True:
            try:
                index, result = self.outbox.get_nowait()
            except Empty:
                break
            job = self.busy.pop(index)
            self.rounds[job['iteration']]['results'][job['name']] = result
        for index, process in enumerate(self.processes):
            if process.exitcode is not None and index in self.busy:
                job = self.busy.pop(index)
                result = dict(
                    iteration=job['iteration'],
                    name=job['name'],
                    error=f'Evaluation worker exited with code {process.exitcode}',
                )
                write_json(job['result'], result)
                self.rounds[job['iteration']]['results'][job['name']] = result
        self._consume()
        if self.stop_iteration is None:
            self._start()
            if self.waiting and self.processes and not any(p.is_alive() for p in self.processes):
                raise RuntimeError(f'All evaluation workers exited; see {self.directory}')
            for index, process in enumerate(self.processes):
                if self.waiting and index not in self.busy and process.is_alive():
                    job = self.waiting.popleft()
                    self.busy[index] = job
                    self.inboxes[index].put(job)
        return self.stop_iteration is not None

    def _status(self):
        write_json(
            self.directory / 'status.json',
            dict(
                pending_checkpoints=sorted(self.rounds),
                queued_sequences=len(self.waiting),
                running_sequences=len(self.busy),
                completed_checkpoints=len(self.history),
                last_evaluated_iteration=self.history[-1]['iteration'] if self.history else None,
                consecutive_successes=self.streak,
                successful_checkpoint_iteration=self.stop_iteration,
                gpus=self.gpus,
                workers=self.worker_count,
            ),
        )

    def drain(self):
        print(
            '[ContactForge evaluation] training limit reached; finishing queued evaluations',
            flush=True,
        )
        while self.rounds and not self.poll():
            self._status()
            time.sleep(self.settings['poll_seconds'])
        self._status()
        return self.stop_iteration is not None

    def state_dict(self):
        self._status()
        return dict(
            directory=str(self.directory), successful_checkpoint_iteration=self.stop_iteration
        )

    def summary(self):
        self._status()
        return dict(
            directory=str(self.directory),
            completed_checkpoints=len(self.history),
            successful_checkpoint_iteration=self.stop_iteration,
            successful_checkpoint_manifest=(
                str(self.directory / 'successful_checkpoint.json')
                if self.stop_iteration is not None
                else None
            ),
        )

    def close(self):
        if self.closed:
            return
        self.closed = True
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=3)
        for inbox in self.inboxes:
            inbox.cancel_join_thread()
            inbox.close()
        self.outbox.cancel_join_thread()
        self.outbox.close()
