from copy import deepcopy
import gc
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from contactforge.runners.evaluation import evaluate


class CurriculumEvaluator:
    def __init__(self, plan, output):
        self.plan = deepcopy(plan)
        self.output = Path(output)
        self.session = {}
        self.evaluation_seconds = 0.
        self.last_finished = time.perf_counter()

    def __call__(self, runner):
        curriculum = runner.mdp.curriculum

        if not curriculum.settings['evaluation_enabled']:
            return
        every = curriculum.settings['eval_every']
        if (not every or (runner.iteration % every and runner.iteration != runner.cfg.iterations)
                or runner.iteration <= curriculum.last_evaluation):
            return
        destination = self.output / 'curriculum' / f'iter_{runner.iteration:06d}'
        started = time.perf_counter()
        training_seconds = started - self.last_finished
        snapshot = runner._checkpoint(include_optimizers=False)
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        devices = [runner.env_device.index or 0] if runner.env_device.type == 'cuda' else []
        print(f'[curriculum] iteration {runner.iteration}: evaluating all trajectories from start to end', flush=True)
        try:
            with torch.random.fork_rng(devices=devices):
                report = evaluate(self.plan, None, destination, start_seconds=0,
                                  failure_tail_seconds=curriculum.settings.get('failure_tail_seconds'),
                                  checkpoint_data=snapshot,
                                  score_rewards=curriculum.settings['evaluation_score_rewards'],
                                  session=self.session if curriculum.settings['reuse_evaluation'] else None)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            if not curriculum.settings['reuse_evaluation']:
                gc.collect()
        reports = report.get('motions') or {runner.mdp.motions.names[0]: report}
        promoted = curriculum.update(reports, runner.iteration)
        if (curriculum.settings['final_checkpoint'] == 'latest_success'
                and curriculum.successful_iterations
                and curriculum.successful_iterations[-1] == runner.iteration):
            temporary = self.output / 'latest_success.pt.tmp'
            torch.save(snapshot, temporary)
            temporary.replace(self.output / 'latest_success.pt')
            selected = dict(iteration=runner.iteration, evaluation=str(destination.resolve()),
                            evaluated_stages=[item['stage'] for item in snapshot['curriculum']['motions']],
                            success=True)
            (self.output / 'latest_success.json').write_text(json.dumps(selected, indent=2) + '\n')
        runner.sync_curriculum()
        state = curriculum.state_dict()
        state.update(settings=curriculum.settings, promoted=promoted)
        (destination / 'curriculum.json').write_text(json.dumps(state, indent=2) + '\n')
        temporary = self.output / 'curriculum.json.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(self.output / 'curriculum.json')
        print(f'[curriculum] promoted {len(promoted)}/{len(reports)} trajectories; '
              f'stages={curriculum.stage.tolist()}', flush=True)
        elapsed = time.perf_counter() - started
        self.evaluation_seconds += elapsed
        timing = dict(iteration=runner.iteration, evaluation_seconds=elapsed,
                      training_seconds_since_previous_evaluation=training_seconds,
                      evaluation_fraction=elapsed / (training_seconds + elapsed),
                      cumulative_evaluation_seconds=self.evaluation_seconds,
                      **report.get('timing', {}))
        (destination / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
        print(f'[training evaluation] {elapsed:.2f}s; interval overhead '
              f'{100 * timing["evaluation_fraction"]:.2f}%', flush=True)
        self.last_finished = time.perf_counter()
        if curriculum.settings['early_stop_successes']:
            print(f'[training evaluation] consecutive full-set successes: '
                  f'{len(curriculum.successful_iterations)}/{curriculum.settings["early_stop_successes"]}', flush=True)
        if curriculum.early_stop_reached:
            return ('successful_evaluation_at_max_speed_curriculum'
                    if curriculum.settings['early_stop_at_max_stage']
                    else 'consecutive_successful_training_evaluations')

    def finalize(self, runner):
        if runner.mdp.curriculum.settings['final_checkpoint'] != 'latest_success':
            return {}
        source = self.output / 'latest_success.pt'
        if source.is_file():
            selected = json.loads((self.output / 'latest_success.json').read_text())
            selected['selection'] = 'latest_success'
        else:
            source = self.output / 'last.pt'
            selected = dict(iteration=runner.iteration, success=False, evaluation=None,
                            selection='last_no_success')
        temporary = self.output / 'final.pt.tmp'
        shutil.copyfile(source, temporary)
        temporary.replace(self.output / 'final.pt')
        selected.update(checkpoint=str((self.output / 'final.pt').resolve()),
                        source_checkpoint=str(source.resolve()), training_iteration=runner.iteration)
        (self.output / 'final_checkpoint.json').write_text(json.dumps(selected, indent=2) + '\n')
        print(f'[final checkpoint] {selected["selection"]}: iteration {selected["iteration"]}; '
              f'success={selected["success"]}', flush=True)
        return dict(final_checkpoint=selected)
