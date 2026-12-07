from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os

from contactforge.utils.paths import ROOT

def path(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT/p).resolve()


def load(config_path, dataset=None, wm_checkpoint=None):
    config = json.loads(Path(config_path).read_text())
    plan = json.loads(path(config.get('hyperparameters', config.get('plan_template'))).read_text())
    hand_path = path(config['hand_config'])
    hand = json.loads(hand_path.read_text())

    registered = ROOT/'configs/hands'/(hand['name']+'.json')
    if json.loads(registered.read_text()) != hand:
        raise ValueError('Place the selected hand definition in configs/hands/<name>.json')
    from contactforge.data.dataset import load_motions
    motions = load_motions(path(dataset or config['dataset_file']), config.get('sequences'))
    plan.update(name=config['name'], hand=hand, hand_config=str(hand_path), motions=motions)
    from contactforge.runners.config import LearningConfig
    from contactforge.tasks.curriculum import DEFAULTS
    plan['learner'] = {'iterations': LearningConfig.iterations, 'ckpt_every': LearningConfig.ckpt_every} | plan.get('learner', {})
    plan['curriculum'] = DEFAULTS | plan.get('curriculum', {})
    plan['learner'].update(config.get('learner',{}))
    plan['runtime'].update(config.get('runtime',{}))
    plan['async_evaluation'] = deepcopy(config.get('async_evaluation', plan.get('async_evaluation', {})))
    for section in ['curriculum','success','saving']:
        plan[section].update(config.get(section,{}))
    for key in ['contact_point_map','collision_mesh_profile']:
        if plan['learner'].get(key):plan['learner'][key]=str(path(plan['learner'][key]))

    if hand['name'] != 'sharpa_w01' and 'collision_mesh_profile' not in config.get('learner',{}):
        plan['learner']['collision_mesh_profile']=None
    for key in ['robot_xml','canonical_data']:
        if hand.get(key):hand[key]=str(path(hand[key]))
    plan['hand_sha256']=hashlib.sha256(hand_path.read_bytes()).hexdigest()
    plan['checkpoint']=None
    checkpoint = wm_checkpoint or config.get('wm_checkpoint')
    config['wm_checkpoint'] = str(path(checkpoint)) if checkpoint else None
    config['policy_warmup_iterations'] = int(config.get('policy_warmup_iterations',
        plan['training'].get('policy_warmup_iterations', 100)))
    plan['training'].update(mode=config.get('training_mode', 'shared'), wm_checkpoint=config['wm_checkpoint'],
        policy_warmup_iterations=config['policy_warmup_iterations'])
    if checkpoint:plan['learner']['wm_only_iters']=0
    return config, plan, motions


def validate(plan, motions):
    from contactforge.runners.config import RunConfig
    RunConfig(**plan['learner'])
    from contactforge.tasks.curriculum import validate as validate_curriculum
    validate_curriculum(plan['curriculum'])
    for motion in motions:
        directory=Path(motion['path'])
        for name in ['reference.npz','scene.xml','hand.json','manifest.json']:
            if not (directory/name).is_file():raise FileNotFoundError(directory/name)
        actual=json.loads((directory/'hand.json').read_text())
        if actual['name'] != plan['hand']['name']:
            raise ValueError(f"{motion['name']}: dataset hand {actual['name']} != selected hand {plan['hand']['name']}")
    l=plan['learner']
    training=plan['training']
    if training['mode'] not in ('shared', 'per_sequence', 'single_sequence'):
        raise ValueError('training_mode must be shared or per_sequence')
    if training['mode'] == 'single_sequence' and len(motions) != 1:
        raise ValueError('A sequence worker must load exactly one sequence')
    if l['policy_kind'] != 'joint':
        raise ValueError('ContactForge requires JointPolicy')
    if training.get('wm_checkpoint') and not Path(training['wm_checkpoint']).is_file():
        raise FileNotFoundError(training['wm_checkpoint'])
    if training.get('policy_warmup_iterations',100) < 0:raise ValueError('policy_warmup_iterations must be nonnegative')
    evaluation=plan.get('async_evaluation', {})
    if evaluation.get('enabled'):
        assert evaluation['gpus'] and evaluation['workers_per_gpu'] > 0
        assert evaluation['threads_per_worker'] > 0 and evaluation['poll_seconds'] > 0
        assert plan['curriculum']['evaluation_enabled']
        assert plan['curriculum']['eval_every'] > 0
        assert plan['curriculum']['eval_every'] % l['ckpt_every'] == 0
    assert l['hand_weight']==2 and l['pen_weight']==1
    assert not l['policy_contact'] and not l['contact_tracking']
    assert all(l[k]==0 for k in ['w_penetration','w_contact_penetration','w_unexpected_contact'])
    assert l['compile'] and l['compile_policy'] and l['wm_full_graph']
    if l.get('wm_vertex_contact'):
        import numpy as np
        with np.load(l['contact_point_map']) as mapping:
            assert len(mapping['points_local_m']) == l['contact_point_count']
        for motion in motions:
            if not (Path(motion['path'])/l['mhr_contact_labels_file']).is_file():
                raise FileNotFoundError(Path(motion['path'])/l['mhr_contact_labels_file'])
    return dict(name=plan['name'],hand=plan['hand']['name'],sequences=len(motions),
                training_mode=training['mode'],
                wm_contact_points=l.get('contact_point_count',0) if l.get('wm_vertex_contact') else 0,
                policy_contact_reward=False,hand_object_weights=[2,1],collision_penalties=False,
                compile=True,compile_policy=True,wm_full_graph=True,checkpoint_every=l['ckpt_every'],
                iterations=l['iterations'], curriculum_enabled=plan['curriculum']['enabled'],
                eval_every=plan['curriculum']['eval_every'],
                consecutive_full_set_successes=plan['curriculum']['early_stop_successes'],
                async_evaluation=evaluation,
                initialization='pretrained_wm' if training.get('wm_checkpoint') else 'scratch',
                wm_checkpoint=training.get('wm_checkpoint'),
                wm_warmup_iterations=l['wm_only_iters'],
                policy_warmup_iterations=training.get('policy_warmup_iterations',100) if training.get('wm_checkpoint') else 0)


def materialize(plan,motions,output):
    folder=Path(output)/'dataset';folder.mkdir(parents=True,exist_ok=True)
    (folder/'motions.json').write_text(json.dumps(dict(motions=motions),indent=2)+'\n')
    plan=deepcopy(plan);plan.update(data_dir=str(folder.resolve()),dataset_dir=str(folder.resolve()))
    return plan


def cache_environment():
    cache=Path(os.environ.get('HAND_MIMIC_CACHE_ROOT',
        f'/var/tmp/hand_mimic_compile_{os.getuid()}'))/ROOT.name/('gpu'+os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    cache.mkdir(parents=True,exist_ok=True)
    print('PERSISTENT_LOCAL_COMPILE_CACHE',cache,flush=True)

    for variable,sub in [('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton'),('WARP_CACHE_PATH','warp')]:
        folder=cache/sub;folder.mkdir(exist_ok=True)
        os.environ[variable]=str(folder)
    import warp as wp
    wp.config.kernel_cache_dir=os.environ['WARP_CACHE_PATH']
