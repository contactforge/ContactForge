import math

import torch


NAMES = ('finger_velocity', 'finger_acceleration', 'wrist_linear_velocity',
         'wrist_angular_velocity', 'wrist_linear_acceleration', 'wrist_angular_acceleration')
DEFAULTS = dict(enabled=True, evaluation_enabled=True, early_stop_successes=2, eval_every=50, step_fraction=.03, max_fraction=.30,
                early_stop_at_max_stage=False, final_checkpoint='last',
                reuse_evaluation=False, evaluation_score_rewards=True,
                finger_velocity_share=.30, wrist_velocity_share=.40,
                baseline_floor=[.1, 1., .01, .1, .1, 1.])


def validate(settings):
    settings = DEFAULTS | settings
    if type(settings['enabled']) is not bool:
        raise ValueError('curriculum.enabled must be boolean')
    for key in ('evaluation_enabled', 'reuse_evaluation', 'evaluation_score_rewards', 'early_stop_at_max_stage'):
        if type(settings[key]) is not bool:
            raise ValueError(f'curriculum.{key} must be boolean')
    if settings['early_stop_at_max_stage'] and not settings['enabled']:
        raise ValueError('Stopping at maximum curriculum stage requires curriculum.enabled')
    if settings['final_checkpoint'] not in ('last', 'latest_success'):
        raise ValueError('curriculum.final_checkpoint must be last or latest_success')
    if settings['final_checkpoint'] == 'latest_success' and not settings['eval_every']:
        raise ValueError('Selecting a successful checkpoint requires periodic evaluation')
    if type(settings['early_stop_successes']) is not int or settings['early_stop_successes'] < 0:
        raise ValueError('curriculum.early_stop_successes must be a nonnegative integer')
    if settings['early_stop_successes'] and not settings['eval_every']:
        raise ValueError('Early stopping requires periodic full-trajectory evaluation')
    if type(settings['eval_every']) is not int or settings['eval_every'] < 0:
        raise ValueError('curriculum.eval_every must be a nonnegative iteration count')
    if not 0 < settings['step_fraction'] <= settings['max_fraction'] <= 1:
        raise ValueError('Expected 0 < curriculum.step_fraction <= max_fraction <= 1')
    if any(not 0 <= settings[key] <= 1 for key in ('finger_velocity_share', 'wrist_velocity_share')):
        raise ValueError('Curriculum velocity shares must be in [0, 1]')
    if len(settings['baseline_floor']) != 6 or any(not math.isfinite(x) or x <= 0 for x in settings['baseline_floor']):
        raise ValueError('curriculum.baseline_floor needs six positive physical scales')


def motion_energy(task, state, previous_state, dt=None):
    dt = task.control_dt if dt is None else dt
    _, _, v, w = task.kin(state[4], wrist_only=True, qd=state[5])
    _, _, pv, pw = task.kin(previous_state[4], wrist_only=True, qd=previous_state[5])
    return torch.stack((state[5][..., 6:].square().mean(-1),
                        ((state[5][..., 6:] - previous_state[5][..., 6:]) / dt).square().mean(-1),
                        v.square().sum(-1), w.square().sum(-1),
                        ((v - pv) / dt).square().sum(-1), ((w - pw) / dt).square().sum(-1)), -1)


class MotionCurriculum:
    condition_dim = 7

    def __init__(self, motions, settings, device):
        self.settings = DEFAULTS | settings
        validate(self.settings)
        self.motions = motions
        self.stage = torch.zeros(motions.count, dtype=torch.long, device=device)
        self.baseline = torch.zeros(motions.count, 6, device=device)
        self.ready = torch.zeros(motions.count, dtype=torch.bool, device=device)
        self.floor = torch.tensor(self.settings['baseline_floor'], device=device)
        self.last_evaluation = -1
        self.successful_iterations = []
        self.max_stage_successful_iterations = []

    def fractions(self, frames):
        if not self.settings['enabled']:
            return torch.zeros_like(frames, dtype=self.baseline.dtype)
        ids = self.motions.motion_ids(frames)
        return (self.stage[ids] * self.settings['step_fraction']).clamp(max=self.settings['max_fraction'])

    def condition(self, frames):
        baseline = self.baseline[self.motions.motion_ids(frames)]
        return torch.cat((self.fractions(frames)[..., None], baseline / (baseline + self.floor)), -1)

    def relative_reduction(self, energy, frames):
        baseline = self.baseline[self.motions.motion_ids(frames)]

        eps = self.floor * 1e-4
        reduction = ((torch.sqrt(baseline.square() + eps.square())
                      - torch.sqrt(energy + eps.square())) / baseline.clamp_min(self.floor)).clamp(-1, 1)
        return reduction

    def terms(self, task, state, previous_state, frames, dt=None):
        if not self.settings['enabled']:
            return {f'smooth_{name}': torch.zeros_like(frames, dtype=state[0].dtype) for name in NAMES}
        reduction = self.relative_reduction(motion_energy(task, state, previous_state, dt), frames)
        hand = 8 * task.cfg.hand_weight / (task.cfg.hand_weight + task.cfg.pen_weight)
        wrist, finger = task.cfg.wrist_budget, hand - task.cfg.wrist_budget
        fv, wv = self.settings['finger_velocity_share'], self.settings['wrist_velocity_share']
        weights = reduction.new_tensor((finger * fv, finger * (1 - fv), wrist * wv / 2,
                                      wrist * wv / 2, wrist * (1 - wv) / 2, wrist * (1 - wv) / 2))
        values = reduction * weights * self.fractions(frames)[..., None]
        return {f'smooth_{name}': values[..., i] for i, name in enumerate(NAMES)}

    def update(self, reports, iteration):
        if iteration <= self.last_evaluation:
            return []
        complete = len(reports) == self.motions.count and all(
            name in reports and reports[name]['success'] and reports[name]['start_frame'] == 0
            and reports[name]['reached_reference_end'] and reports[name]['reset_count'] == 0
            for name in self.motions.names)
        self.successful_iterations = self.successful_iterations + [iteration] if complete else []
        promoted = []
        cap = math.ceil(self.settings['max_fraction'] / self.settings['step_fraction'])

        at_max = self.settings['enabled'] and bool((self.stage >= cap).all())
        self.max_stage_successful_iterations = (self.max_stage_successful_iterations + [iteration]
                                                if complete and at_max else [])
        for index, name in enumerate(self.motions.names):
            if not self.settings['enabled']:
                break
            report = reports[name]
            if not (report['success'] and report['start_frame'] == 0
                    and report['reached_reference_end'] and report['reset_count'] == 0):
                continue
            baseline = self.baseline.new_tensor([report['motion_rms'][key] for key in NAMES])
            if not torch.isfinite(baseline).all() or (baseline < 0).any():
                raise ValueError(f'Invalid successful motion baseline: {name}')
            if not self.ready[index]:
                self.baseline[index].copy_(baseline)
                self.ready[index] = True
            if self.stage[index] < cap:
                self.stage[index] += 1
                promoted.append(name)
        self.last_evaluation = iteration
        return promoted

    @property
    def early_stop_reached(self):
        count = self.settings['early_stop_successes']
        successful = (self.max_stage_successful_iterations if self.settings['early_stop_at_max_stage']
                      else self.successful_iterations)
        return bool(count and len(successful) >= count)

    def state_dict(self):
        return dict(last_evaluation=self.last_evaluation,
                    max_stage_successful_iterations=list(self.max_stage_successful_iterations),
                    successful_iterations=list(self.successful_iterations), motions=[dict(
            name=item['name'], reference_sha256=item['reference_sha256'],
            stage=int(self.stage[i]), ready=bool(self.ready[i]), baseline=self.baseline[i].tolist(),
        ) for i, item in enumerate(self.motions.metadata)])

    def load_state_dict(self, saved, motion_name=None):
        self.last_evaluation = saved.get('last_evaluation', -1)
        self.successful_iterations = []
        self.max_stage_successful_iterations = []
        self.stage.zero_()
        self.baseline.zero_()
        self.ready.zero_()
        for i, item in enumerate(self.motions.metadata):
            candidates = [entry for entry in saved.get('motions', [])
                          if entry['reference_sha256'] == item['reference_sha256']]
            named = [entry for entry in candidates if entry['name'] == (motion_name or item['name'])]
            match = named[0] if named else candidates[0] if len(candidates) == 1 else None
            if match is not None:
                self.stage[i] = match['stage']
                self.baseline[i].copy_(self.baseline.new_tensor(match['baseline']))
                self.ready[i] = match['ready']
        previous = {(item['name'], item['reference_sha256']) for item in saved.get('motions', [])}
        current = {(item['name'], item['reference_sha256']) for item in self.motions.metadata}
        if previous == current:
            self.successful_iterations = list(saved.get('successful_iterations', []))
            self.max_stage_successful_iterations = list(saved.get('max_stage_successful_iterations', []))
