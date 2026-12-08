DEFAULTS = dict(
    evaluation_enabled=True,
    early_stop_successes=2,
    eval_every=50,
    final_checkpoint='last',
    reuse_evaluation=False,
    evaluation_score_rewards=True,
    failure_tail_seconds=None,
)


def validate(settings):
    settings = DEFAULTS | settings
    for key in ('evaluation_enabled', 'reuse_evaluation', 'evaluation_score_rewards'):
        if type(settings[key]) is not bool:
            raise ValueError(f'evaluation.{key} must be boolean')
    if settings['final_checkpoint'] not in ('last', 'latest_success'):
        raise ValueError('evaluation.final_checkpoint must be last or latest_success')
    if type(settings['early_stop_successes']) is not int or settings['early_stop_successes'] < 0:
        raise ValueError('evaluation.early_stop_successes must be a nonnegative integer')
    if type(settings['eval_every']) is not int or settings['eval_every'] < 0:
        raise ValueError('evaluation.eval_every must be a nonnegative integer')
    if not settings['eval_every'] and (
        settings['early_stop_successes'] or settings['final_checkpoint'] == 'latest_success'
    ):
        raise ValueError('Early stopping and checkpoint selection require periodic evaluation')


class SuccessTracker:
    def __init__(self, motions, settings):
        self.settings = DEFAULTS | settings
        validate(self.settings)
        self.motions = motions
        self.last_evaluation = -1
        self.successful_iterations = []

    def update(self, reports, iteration):
        if iteration <= self.last_evaluation:
            return
        complete = len(reports) == self.motions.count and all(
            name in reports
            and reports[name]['success']
            and reports[name]['start_frame'] == 0
            and reports[name]['reached_reference_end']
            and reports[name]['reset_count'] == 0
            for name in self.motions.names
        )
        consecutive = iteration == self.last_evaluation + self.settings['eval_every']
        self.successful_iterations = (
            (self.successful_iterations if consecutive else []) + [iteration] if complete else []
        )
        self.last_evaluation = iteration

    @property
    def early_stop_reached(self):
        count = self.settings['early_stop_successes']
        return bool(count and len(self.successful_iterations) >= count)

    def state_dict(self):
        return dict(
            last_evaluation=self.last_evaluation,
            successful_iterations=list(self.successful_iterations),
            motions=[
                dict(name=item['name'], reference_sha256=item['reference_sha256'])
                for item in self.motions.metadata
            ],
        )

    def load_state_dict(self, saved):
        previous = {(item['name'], item['reference_sha256']) for item in saved.get('motions', [])}
        current = {(item['name'], item['reference_sha256']) for item in self.motions.metadata}
        self.last_evaluation = saved.get('last_evaluation', -1) if previous == current else -1
        self.successful_iterations = (
            list(saved.get('successful_iterations', [])) if previous == current else []
        )
