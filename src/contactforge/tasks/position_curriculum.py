import math
import torch


DEFAULTS = dict(enabled=False, start_m=0.06, end_m=0.02, start_iteration=100, end_iteration=500)


def validate(settings):
    settings = DEFAULTS | (settings or {})
    if set(settings) != set(DEFAULTS):
        raise ValueError('Unknown position_error_curriculum fields')
    if type(settings['enabled']) is not bool:
        raise ValueError('position_error_curriculum.enabled must be boolean')
    start, end = settings['start_m'], settings['end_m']
    if not (math.isfinite(start) and math.isfinite(end) and 0 < end <= start):
        raise ValueError('Position thresholds require 0 < end_m <= start_m')
    first, last = settings['start_iteration'], settings['end_iteration']
    if type(first) is not int or type(last) is not int or not 0 <= first < last:
        raise ValueError('Position curriculum requires 0 <= start_iteration < end_iteration')
    return settings


class PositionErrorCurriculum:
    def __init__(self, settings, fixed_threshold, device):
        self.settings = validate(settings)
        self.fixed_threshold = fixed_threshold
        self.condition_dim = int(self.settings['enabled'])

        self.threshold = torch.tensor(fixed_threshold, device=device, dtype=torch.float32)
        self.set_iteration(0)

    def set_iteration(self, iteration):
        self.iteration = iteration
        value = self.fixed_threshold
        if self.settings['enabled']:
            first, last = self.settings['start_iteration'], self.settings['end_iteration']
            fraction = min(1.0, max(0.0, (iteration - first) / (last - first)))
            value = self.settings['start_m'] + fraction * (
                self.settings['end_m'] - self.settings['start_m']
            )
        self.threshold.fill_(value)

    def condition(self, frames):
        return (self.threshold / self.settings['start_m']).expand(*frames.shape, 1)
