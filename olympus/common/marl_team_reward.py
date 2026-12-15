"""Bounded rewards for multi-agent congestion-control learners.

Each worker supplies a non-negative local reward that already rises with its
share of bottleneck utilization.  The learner averages those rewards over the
scheduled flows, then scales that team utility by the observed allocation
fairness::

    team_reward = mean(local_reward) * max(
        min_reward_fraction,
        1 - fairness_weight * R_fair,
    )

``ma_dreamer`` uses bounded per-agent credit: each
flow keeps a configurable stake in its local utility and an above-mean flow
receives an additional multiplicative discount. The shared scalar remains
available for algorithms that need a single team target. Neither formulation
can become negative.
"""

import numpy as np
import torch


DEFAULT_FAIRNESS_WEIGHT = 0.75
DEFAULT_MIN_REWARD_FRACTION = 0.1
DEFAULT_CREDIT_LOCAL_WEIGHT = 0.5
DEFAULT_CREDIT_OVER_SHARE_WEIGHT = 0.5
TEAM_REWARD_FORMULA = 'scaled_mean_cv_v2'
MA_DREAMER_CREDIT_FORMULA = 'ma_dreamer_bounded_per_agent_credit_cv_v2'
LOCAL_H_CREDIT_FORMULA = 'local_h_bounded_per_agent_credit_cv_v2'

# Fail loudly when an old configuration is reused.  Silently accepting these
# keys previously made the resolved YAML disagree with the reward that ran.
REMOVED_TEAM_REWARD_KEYS = frozenset({
    'fairness_cap',
    'over_weight',
    'penalty_floor',
    'penalty_mode',
    'per_agent_credit',
    'team_alpha',
})


def assert_team_reward_checkpoint_compatible(
        checkpoint, source='checkpoint', expected=TEAM_REWARD_FORMULA):
    """Reject training state learned under a different team objective."""
    actual = checkpoint.get('team_reward_formula')
    if actual != expected:
        raise ValueError(
            f'{source} has incompatible team_reward_formula: expected '
            f'{expected!r}, got {actual!r}; start a fresh run')


def team_reward_options(reward_cfg=None, training_cfg=None):
    """Validate and resolve the two team-reward settings.

    ``training_cfg`` remains a compatibility source for the two retained
    settings only.  Removed settings are rejected from either mapping.
    """
    reward_cfg = dict(reward_cfg or {})
    training_cfg = dict(training_cfg or {})
    stale = sorted(
        REMOVED_TEAM_REWARD_KEYS.intersection(reward_cfg)
        | REMOVED_TEAM_REWARD_KEYS.intersection(training_cfg)
    )
    if stale:
        raise ValueError(
            'removed multi-agent reward setting(s): '
            f'{", ".join(stale)}; use fairness_weight and '
            'min_reward_fraction, plus credit_local_weight and '
            'credit_over_share_weight for per-agent credit')

    fairness_weight = float(reward_cfg.get(
        'fairness_weight',
        training_cfg.get('fairness_weight', DEFAULT_FAIRNESS_WEIGHT),
    ))
    min_reward_fraction = float(reward_cfg.get(
        'min_reward_fraction',
        training_cfg.get(
            'min_reward_fraction', DEFAULT_MIN_REWARD_FRACTION),
    ))
    if not np.isfinite(fairness_weight) or fairness_weight < 0.0:
        raise ValueError('fairness_weight must be finite and non-negative')
    if (not np.isfinite(min_reward_fraction)
            or not 0.0 <= min_reward_fraction <= 1.0):
        raise ValueError('min_reward_fraction must be in [0, 1]')
    return fairness_weight, min_reward_fraction


def per_agent_credit_options(reward_cfg=None, training_cfg=None):
    """Resolve the two shared settings and two per-agent credit settings."""
    reward_cfg = dict(reward_cfg or {})
    training_cfg = dict(training_cfg or {})
    fairness_weight, min_reward_fraction = team_reward_options(
        reward_cfg, training_cfg)
    credit_local_weight = float(reward_cfg.get(
        'credit_local_weight',
        training_cfg.get(
            'credit_local_weight', DEFAULT_CREDIT_LOCAL_WEIGHT),
    ))
    credit_over_share_weight = float(reward_cfg.get(
        'credit_over_share_weight',
        training_cfg.get(
            'credit_over_share_weight',
            DEFAULT_CREDIT_OVER_SHARE_WEIGHT),
    ))
    if (not np.isfinite(credit_local_weight)
            or not 0.0 <= credit_local_weight <= 1.0):
        raise ValueError('credit_local_weight must be in [0, 1]')
    if (not np.isfinite(credit_over_share_weight)
            or credit_over_share_weight < 0.0):
        raise ValueError(
            'credit_over_share_weight must be finite and non-negative')
    return (
        fairness_weight,
        min_reward_fraction,
        credit_local_weight,
        credit_over_share_weight,
    )


def r_fair_from_avg_throughput(avg_throughput, mask=None, eps: float = 1e-9):
    """Compute throughput coefficient of variation over the active flows.

        R_fair = sqrt(
            n * sum_i (x_i - mean(x))^2
            / (sum_i x_i)^2
        )

    This is ``std(x) / mean(x)``. Lower is fairer and equal allocation is
    zero. Unlike the previous ``CV / n`` metric, the same relative allocation
    has the same value for every active-agent count. Inactive agents are
    excluded through ``mask``. NumPy arrays and torch tensors are both
    supported; the final dimension is the agent axis and is reduced.
    """
    if isinstance(avg_throughput, torch.Tensor):
        x = avg_throughput.float().clamp_min(0.0)
        valid = (
            torch.ones_like(x)
            if mask is None else mask.to(x).clamp(0.0, 1.0)
        )
        n = valid.sum(dim=-1)
        total = (x * valid).sum(dim=-1)
        mean = total / n.clamp_min(1.0)
        numerator = (((x - mean.unsqueeze(-1)) * valid) ** 2).sum(dim=-1)
        denominator = total.square()
        value = torch.sqrt(
            n * numerator / denominator.clamp_min(float(eps)))
        good = (n > 1.0) & (total > float(eps))
        return torch.where(good, value, torch.zeros_like(value))

    x = np.clip(np.asarray(avg_throughput, dtype=np.float64), 0.0, None)
    valid = (
        np.ones_like(x)
        if mask is None
        else np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    )
    n = valid.sum(axis=-1)
    total = (x * valid).sum(axis=-1)
    mean = total / np.maximum(n, 1.0)
    numerator = np.square(
        (x - np.expand_dims(mean, -1)) * valid).sum(axis=-1)
    denominator = np.square(total)
    value = np.sqrt(
        n * numerator / np.maximum(denominator, float(eps)))
    return np.where((n > 1.0) & (total > float(eps)), value, 0.0)


def over_share_fraction(avg_throughput, mask=None, eps: float = 1e-9):
    """Return each flow's above-mean throughput relative to the fair share.

    The trailing agent dimension is preserved. Inactive flows, flows at or
    below the active-flow mean, and single-flow transitions return zero. The
    active-flow mean is the fair share, so this normalization is invariant to
    the number of active agents.
    """
    if isinstance(avg_throughput, torch.Tensor):
        x = avg_throughput.float().clamp_min(0.0)
        valid = (
            torch.ones_like(x)
            if mask is None else mask.to(x).clamp(0.0, 1.0)
        )
        x = x * valid
        n = valid.sum(dim=-1)
        total = x.sum(dim=-1)
        mean = total / n.clamp_min(1.0)
        over = (x - mean.unsqueeze(-1)).clamp_min(0.0) / mean.clamp_min(
            float(eps)).unsqueeze(-1)
        good = ((n > 1.0) & (total > float(eps))).unsqueeze(-1)
        return torch.where(good, over * valid, torch.zeros_like(over))

    x = np.clip(np.asarray(avg_throughput, dtype=np.float64), 0.0, None)
    valid = (
        np.ones_like(x)
        if mask is None
        else np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    )
    x = x * valid
    n = valid.sum(axis=-1)
    total = x.sum(axis=-1)
    mean = total / np.maximum(n, 1.0)
    over = np.clip(x - np.expand_dims(mean, -1), 0.0, None)
    over /= np.expand_dims(np.maximum(mean, float(eps)), -1)
    good = np.expand_dims((n > 1.0) & (total > float(eps)), -1)
    return np.where(good, over * valid, 0.0)


def team_reward(local_rewards, avg_throughput, mask,
                fairness_weight: float = DEFAULT_FAIRNESS_WEIGHT,
                min_reward_fraction: float = DEFAULT_MIN_REWARD_FRACTION):
    """Return ``(team_reward, R_fair, fairness_discount)``.

    ``team_reward`` and ``R_fair`` reduce the final agent dimension.  The
    discount is a dimensionless fraction in ``[0, 1-min_reward_fraction]``.
    A single active flow has ``R_fair=0`` and therefore receives the unmodified
    mean local reward.
    """
    fairness_weight, min_reward_fraction = team_reward_options({
        'fairness_weight': fairness_weight,
        'min_reward_fraction': min_reward_fraction,
    })
    max_discount = 1.0 - min_reward_fraction

    if isinstance(local_rewards, torch.Tensor):
        valid = mask.to(local_rewards).clamp(0.0, 1.0)
        base = (local_rewards * valid).sum(dim=-1) / valid.sum(
            dim=-1).clamp_min(1.0)
        fairness = r_fair_from_avg_throughput(avg_throughput, valid)
        discount = (fairness * fairness_weight).clamp(0.0, max_discount)
    else:
        valid = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
        rewards = np.asarray(local_rewards, dtype=np.float64)
        base = (rewards * valid).sum(axis=-1) / np.maximum(
            valid.sum(axis=-1), 1.0)
        fairness = r_fair_from_avg_throughput(avg_throughput, valid)
        discount = np.clip(fairness * fairness_weight, 0.0, max_discount)

    return base * (1.0 - discount), fairness, discount


def per_agent_credit_reward(
        local_rewards, avg_throughput, mask,
        fairness_weight: float = DEFAULT_FAIRNESS_WEIGHT,
        min_reward_fraction: float = DEFAULT_MIN_REWARD_FRACTION,
        credit_local_weight: float = DEFAULT_CREDIT_LOCAL_WEIGHT,
        credit_over_share_weight: float = DEFAULT_CREDIT_OVER_SHARE_WEIGHT):
    """Return bounded credit-assigned rewards for MA-Dreamer variants.

    For active flow ``i``::

        base_i = alpha * local_i + (1 - alpha) * mean(local)
        fair_keep = max(floor, 1 - fairness_weight * R_fair)
        over_keep_i = max(floor, 1 - over_weight * over_share_i)
        reward_i = base_i * fair_keep * over_keep_i

    ``over_share_i`` is zero unless flow ``i`` is above the active-flow mean.
    The result retains the agent dimension and cannot become negative. Returns
    ``(rewards, R_fair, fairness_discount, credit_discount)``; the last item
    retains the agent dimension.
    """
    (
        fairness_weight,
        min_reward_fraction,
        credit_local_weight,
        credit_over_share_weight,
    ) = per_agent_credit_options({
        'fairness_weight': fairness_weight,
        'min_reward_fraction': min_reward_fraction,
        'credit_local_weight': credit_local_weight,
        'credit_over_share_weight': credit_over_share_weight,
    })
    max_discount = 1.0 - min_reward_fraction

    if isinstance(local_rewards, torch.Tensor):
        valid = mask.to(local_rewards).clamp(0.0, 1.0)
        mean_local = (local_rewards * valid).sum(dim=-1) / valid.sum(
            dim=-1).clamp_min(1.0)
        fairness = r_fair_from_avg_throughput(avg_throughput, valid)
        fairness_discount = (fairness * fairness_weight).clamp(
            0.0, max_discount)
        over = over_share_fraction(avg_throughput, valid)
        credit_discount = (over * credit_over_share_weight).clamp(
            0.0, max_discount)
        base = (
            credit_local_weight * local_rewards
            + (1.0 - credit_local_weight) * mean_local.unsqueeze(-1)
        )
        rewards = (
            base
            * (1.0 - fairness_discount).unsqueeze(-1)
            * (1.0 - credit_discount)
            * valid
        )
        return rewards, fairness, fairness_discount, credit_discount

    valid = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    rewards = np.asarray(local_rewards, dtype=np.float64)
    mean_local = (rewards * valid).sum(axis=-1) / np.maximum(
        valid.sum(axis=-1), 1.0)
    fairness = r_fair_from_avg_throughput(avg_throughput, valid)
    fairness_discount = np.clip(
        fairness * fairness_weight, 0.0, max_discount)
    over = over_share_fraction(avg_throughput, valid)
    credit_discount = np.clip(
        over * credit_over_share_weight, 0.0, max_discount)
    base = (
        credit_local_weight * rewards
        + (1.0 - credit_local_weight) * np.expand_dims(mean_local, -1)
    )
    result = (
        base
        * np.expand_dims(1.0 - fairness_discount, -1)
        * (1.0 - credit_discount)
        * valid
    )
    return result, fairness, fairness_discount, credit_discount
