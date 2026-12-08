from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from contactforge.runners.experiment_config import load,validate,materialize,cache_environment

def main():
    parser=argparse.ArgumentParser(description='ContactForge training: shared WM or independent sequence runs.')
    parser.add_argument('--config',type=Path,default=ROOT/'training/configs/pick_and_place.json')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--gpu',help='Override training_gpu from the config')
    parser.add_argument('--dataset',type=Path,help='Override the prepared dataset directory or manifest')
    initialization=parser.add_mutually_exclusive_group()
    initialization.add_argument('--resume',type=Path,help='Resume a full run, preserving its warmup progress')
    initialization.add_argument('--wm-checkpoint',type=Path,help='Initialize WM; warm up new policies before joint training')
    parser.add_argument('--mode', choices=('shared', 'per_sequence'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    entry=json.loads(args.config.read_text())
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu if args.gpu is not None else entry.get('training_gpu',0))
    if args.dataset:args.dataset=args.dataset.expanduser().resolve()
    config,plan,motions=load(args.config,args.dataset,args.wm_checkpoint)
    config['training_gpu']=int(os.environ['CUDA_VISIBLE_DEVICES'])
    if args.dataset:config['dataset_file']=str(args.dataset.expanduser().resolve())
    if args.mode:
        config['training_mode']=args.mode
        plan['training']['mode']=args.mode
    if args.resume:plan['training']['wm_checkpoint']=None
    summary=validate(plan,motions)
    print(json.dumps(summary,indent=2),flush=True)
    if args.check:return
    if plan['training']['mode']=='per_sequence' and not args.resume:
        from contactforge.runners.sequence_jobs import run_sequences
        output=(args.output or ROOT/'results'/config['name']/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
        run_sequences(config,motions,output)
        return
    cache_environment()
    import torch
    from contactforge.runners.shared_wm_runner import SharedWMRunner
    torch.set_num_threads(2)
    output=(args.output or (args.resume.resolve().parent if args.resume else
        ROOT/'results'/config['name']/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
    output.mkdir(parents=True,exist_ok=bool(args.resume))
    if args.resume:
        evaluation={key:plan['evaluation'][key] for key in (
            'evaluation_enabled','early_stop_successes','eval_every',
            'reuse_evaluation','evaluation_score_rewards','failure_tail_seconds')}
        async_settings=plan.get('async_evaluation',{})
        iteration_limit=plan['learner']['iterations']
        plan=json.loads((output/'resolved.json').read_text())
        plan.pop('curriculum', None)
        plan['evaluation']=evaluation
        plan['async_evaluation']=async_settings
        plan['learner']['ckpt_every']=evaluation['eval_every']
        plan['learner']['iterations']=iteration_limit
        (output/'resume_evaluation.json').write_text(json.dumps(evaluation,indent=2)+'\n')
    else:
        plan=materialize(plan,motions,output)
        plan['training'].update(sequences=None,wm_checkpoint=config.get('wm_checkpoint'))
        (output/'resolved.json').write_text(json.dumps(plan,indent=2)+'\n')
        (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('TRAINING_OUTPUT',output,flush=True)
    plan['checkpoint']=str(args.resume.resolve()) if args.resume else None
    learner=SharedWMRunner.from_plan(plan,output)
    policies=[p.pi for p in learner.sequences.values()]
    assert len({id(p) for p in policies})==len(policies)
    assert all(p.wm is learner.wm for p in learner.sequences.values())
    result=learner.train(resume=args.resume)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
