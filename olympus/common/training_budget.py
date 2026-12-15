"""An absolute learner-update budget, independent of episode throughput."""

import re


_COMPLETE = re.compile(r'^\[learner\] training complete step=(\d+)$')


def max_training_steps(training):
    value = (training or {}).get('max_steps')
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError('training.max_steps must be a positive integer or null')
    return value


def step_limit_completed(line, target):
    match = _COMPLETE.fullmatch(line.strip())
    return target is not None and match is not None and int(match[1]) >= target


class StepBudget:
    """Freeze updates at the limit while serving workers until episodes drain."""

    def __init__(self, training):
        self.limit = max_training_steps(training)
        self.announced = False

    def reached(self, step, save, broadcast):
        if self.limit is None or step < self.limit:
            return False
        if not self.announced:
            save()
            broadcast()
            print(f'[learner] training complete step={step}', flush=True)
            self.announced = True
        return True
