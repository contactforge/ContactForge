import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from contactforge.runners.experiment_config import cache_environment, load, materialize, validate


def parse_args():
    parser = argparse.ArgumentParser(description='ContactForge skill acquisition.')
    parser.add_argument(
        '--config', type=Path, default=ROOT / 'training/configs/pick_and_place.json'
    )
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--gpu', help='Override training_gpu from the config')
    parser.add_argument('--dataset', type=Path, help='Prepared dataset directory or manifest')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--resume', type=Path, help='Resume a complete training checkpoint')
    initialization.add_argument(
        '--wm-checkpoint', type=Path, help='Initialize WM and warm up new policies'
    )
    parser.add_argument('--mode', choices=('shared', 'per_sequence'))
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def prepare_run(config, plan, motions, output, resume):
    output.mkdir(parents=True, exist_ok=bool(resume))
    if resume:
        evaluation = {
            key: plan['evaluation'][key]
            for key in (
                'evaluation_enabled',
                'early_stop_successes',
                'eval_every',
                'reuse_evaluation',
                'evaluation_score_rewards',
                'failure_tail_seconds',
            )
        }
        saved_plan = json.loads((output / 'resolved.json').read_text())
        saved_plan.pop('curriculum', None)
        saved_plan['evaluation'] = evaluation
        saved_plan['async_evaluation'] = plan.get('async_evaluation', {})
        saved_plan['learner']['ckpt_every'] = evaluation['eval_every']
        saved_plan['learner']['iterations'] = plan['learner']['iterations']
        plan = saved_plan
        (output / 'resume_evaluation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    else:
        plan = materialize(plan, motions, output)
        plan['training'].update(sequences=None, wm_checkpoint=config.get('wm_checkpoint'))
        (output / 'resolved.json').write_text(json.dumps(plan, indent=2) + '\n')
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    plan['checkpoint'] = str(resume.resolve()) if resume else None
    return plan


def main():
    args = parse_args()
    entry = json.loads(args.config.read_text())
    gpu = args.gpu if args.gpu is not None else entry.get('training_gpu', 0)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if args.dataset:
        args.dataset = args.dataset.expanduser().resolve()
    config, plan, motions = load(args.config, args.dataset, args.wm_checkpoint)
    config['training_gpu'] = int(gpu)
    if args.dataset:
        config['dataset_file'] = str(args.dataset)
    if args.mode:
        config['training_mode'] = plan['training']['mode'] = args.mode
    if args.resume:
        plan['training']['wm_checkpoint'] = None
    print(json.dumps(validate(plan, motions), indent=2), flush=True)
    if args.check:
        return

    if args.output:
        output = args.output.resolve()
    elif args.resume:
        output = args.resume.resolve().parent
    else:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        output = ROOT / 'results' / config['name'] / timestamp

    if plan['training']['mode'] == 'per_sequence' and not args.resume:
        from contactforge.runners.sequence_jobs import run_sequences

        run_sequences(config, motions, output)
        return

    cache_environment()
    import torch
    from contactforge.runners.shared_wm_runner import SharedWMRunner

    torch.set_num_threads(2)
    plan = prepare_run(config, plan, motions, output, args.resume)
    print('TRAINING_OUTPUT', output, flush=True)
    runner = SharedWMRunner.from_plan(plan, output)
    policies = [learner.pi for learner in runner.sequences.values()]
    assert len({id(policy) for policy in policies}) == len(policies)
    assert all(learner.wm is runner.wm for learner in runner.sequences.values())
    result = runner.train(resume=args.resume)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
