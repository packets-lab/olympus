"""Open-loop forecast scoring and the skill summaries.

Every window filters ``context`` real ticks, then rolls the prior ``horizon``
ticks ahead on the recorded actions, ``samples`` times. The mean over samples
is the point forecast. Joint and local models, persistence and the trailing
mean are all scored on the same (window, flow, feature, horizon) cells.
Errors are kept per window so skill can be bootstrapped over windows.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, Optional

import numpy as np
import torch

from olympus.world_model_eval.models import symlog

STATE_KINDS = ('model', 'sample', 'persistence', 'trailing', 'spread', 'shuffled')
REWARD_KINDS = ('model', 'last', 'trailing')
FEATURE_HORIZONS = (1, 5, 15, 30)


class StateErrors:
    def __init__(self, n, horizon, dim):
        self.se = {k: np.zeros((n, horizon)) for k in STATE_KINDS}
        self.cells = np.zeros(n)            # flow-feature cells per window
        self.feature = {k: np.zeros((horizon, dim)) for k in ('model', 'persistence', 'trailing')}
        self.rows = 0.0                     # flow rows (cells per feature)
        self.filter_se = np.zeros(n)


class RewardErrors:
    def __init__(self, n, horizon):
        self.se = {k: np.zeros((n, horizon)) for k in REWARD_KINDS}
        self.count = np.zeros((n, horizon))


def _masked_mean(values, weight, dim):
    return (values * weight).sum(dim) / weight.sum(dim).clamp_min(1.0)


def _add(errors: StateErrors, h, sl, owner, mean, sample, spread, last,
         trailing, target):
    """Accumulate ``[rows, D]`` squared errors into the batch ``sl`` at horizon h."""
    n_windows = sl.stop - sl.start
    owner = owner.cpu().numpy()
    for kind, pred in (('model', mean), ('sample', sample), ('persistence', last),
                       ('trailing', trailing)):
        se = (pred - target).square()
        errors.se[kind][sl, h] += np.bincount(
            owner, se.sum(-1).cpu().numpy(), minlength=n_windows)
        if kind in errors.feature:
            errors.feature[kind][h] += se.sum(0).cpu().numpy()
    if spread is not None:
        errors.se['spread'][sl, h] += np.bincount(
            owner, spread.sum(-1).cpu().numpy(), minlength=n_windows)


@torch.no_grad()
def score(joint, local, windows: dict, context: int, horizon: int, samples: int,
          trail: int, batch: int, device='cpu', seed: int = 0, action_check=True):
    """Return ``(joint StateErrors, local StateErrors, RewardErrors)``.

    With ``action_check`` the joint model is rolled out a second time on the
    same forecast actions in a random time order (``se['shuffled']``). A
    model that ignores its actions scores the same on both.
    """
    n, _, agents, dim = windows['x'].shape
    shuffle_rng = np.random.default_rng(seed + 1)
    errors = {'joint': StateErrors(n, horizon, dim), 'local': StateErrors(n, horizon, dim)}
    reward = RewardErrors(n, horizon)
    k = samples
    positions = torch.arange(context, device=device)

    for first in range(0, n, batch):
        sl = slice(first, min(first + batch, n))
        x = torch.as_tensor(windows['x'][sl], device=device)
        a = torch.as_tensor(windows['a'][sl], device=device)
        m = torch.as_tensor(windows['m'][sl], device=device, dtype=x.dtype)
        g = torch.as_tensor(windows['g'][sl], device=device)
        start = torch.as_tensor(windows['start'][sl], device=device)
        members = torch.as_tensor(windows['members'][sl], device=device)
        b = x.shape[0]
        y = symlog(x)

        # Rows = (window, present flow). Joint and local are scored on these;
        # ``owner`` is each row's window within the batch.
        bi, ai = members.nonzero(as_tuple=True)
        owner = bi
        n_rows = len(bi)
        for e in errors.values():
            e.cells[sl] += np.bincount(owner.cpu().numpy(), minlength=b) * dim
            e.rows += n_rows
        recent = slice(context - trail, context)
        ys, ps = y[bi, :, ai], m[bi, :, ai]                       # [R, L, D], [R, L]
        last = ys[:, context - 1]
        trailing = _masked_mean(ys[:, recent], ps[:, recent, None], 1)

        # Reward baselines: last known team reward and its trailing mean.
        known = torch.isfinite(g[:, :context])
        last_at = torch.where(known, positions, torch.full_like(positions, -1)).max(1).values
        r_last = g[:, :context].gather(1, last_at.clamp_min(0)[:, None]).squeeze(1)
        tk = known[:, recent].to(x.dtype)
        r_trail = (torch.nan_to_num(g[:, recent]) * tk).sum(1) / tk.sum(1).clamp_min(1.0)
        r_ok = (last_at >= 0) & (tk.sum(1) > 0)

        # ---- joint model ---------------------------------------------------
        torch.manual_seed(seed * 1_000_003 + first)
        filtered = joint.filter(x, a, m, g, start, context)
        recon = joint.decode(filtered)[bi, ai]
        errors['joint'].filter_se[sl] += np.bincount(
            owner.cpu().numpy(), (recon - last).square().sum(-1).cpu().numpy(), minlength=b)
        state = joint.repeat(filtered, k)
        members_k = members.to(x.dtype).repeat(k, 1)
        for h in range(horizon):
            t = context + h
            state = joint.step(state, a[:, t].repeat(k, 1), members_k)
            pred = joint.decode(state).reshape(k, b, agents, dim)[:, bi, ai]
            _add(errors['joint'], h, sl, owner, pred.mean(0), pred[0],
                 pred.var(0) if k > 1 else None, last, trailing, ys[:, t])
            value = joint.reward(state, members_k)
            if value is None:
                continue
            value = value.reshape(k, b).mean(0)
            target = g[:, t]
            ok = torch.isfinite(target) & r_ok
            clean = torch.nan_to_num(target)
            for kind, pred_r in (('model', value), ('last', r_last), ('trailing', r_trail)):
                se = torch.where(ok, (pred_r - clean).square(), torch.zeros_like(clean))
                reward.se[kind][sl, h] += se.cpu().numpy()
            reward.count[sl, h] += ok.cpu().numpy()

        if action_check:
            order = context + shuffle_rng.permutation(horizon)
            state = joint.repeat(filtered, k)
            for h in range(horizon):
                state = joint.step(state, a[:, order[h]].repeat(k, 1), members_k)
                pred = joint.decode(state).reshape(k, b, agents, dim)[:, bi, ai]
                se = (pred.mean(0) - ys[:, context + h]).square().sum(-1)
                errors['joint'].se['shuffled'][sl, h] += np.bincount(
                    owner.cpu().numpy(), se.cpu().numpy(), minlength=b)

        # ---- local model, flow by flow --------------------------------------
        if local is None or n_rows == 0:
            continue
        xl = x[bi, :, ai]
        al = a[bi, :, ai].unsqueeze(-1)
        absent = ps[:, :context] < 0.5
        start_l = torch.where(absent, positions, torch.full_like(positions, -1)).max(1).values + 1
        torch.manual_seed(seed * 1_000_003 + first + 1)
        state = local.filter(xl, al, ps, start_l, context)
        errors['local'].filter_se[sl] += np.bincount(
            owner.cpu().numpy(),
            (local.decode(state) - last).square().sum(-1).cpu().numpy(), minlength=b)
        state = local.repeat(state, k)
        for h in range(horizon):
            t = context + h
            state = local.step(state, al[:, t].repeat(k, 1))
            pred = local.decode(state).reshape(k, n_rows, dim)
            _add(errors['local'], h, sl, owner, pred.mean(0), pred[0],
                 pred.var(0) if k > 1 else None, last, trailing, ys[:, t])
    return errors['joint'], errors['local'], reward


# ── summaries ────────────────────────────────────────────────────────────────

def _skill(model, persistence, trailing):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1.0 - model / np.minimum(persistence, trailing)


def _bootstrap(fn, n, n_boot, rng):
    """Percentile 95% interval of ``fn(index)`` over window resamples."""
    draws = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # all-NaN columns stay NaN
        return np.nanpercentile(np.asarray(draws), [2.5, 97.5], axis=0)


def _r(values, digits=5):
    if np.ndim(values) == 0:
        v = float(values)
        return None if not math.isfinite(v) else round(v, digits)
    return [_r(v, digits) for v in np.asarray(values)]


def summarize_state(errors: StateErrors, samples: int, n_boot: int, rng) -> dict:
    n, horizon = errors.se['model'].shape
    cells = errors.cells.sum()

    def curves(index=None):
        se = {k: v if index is None else v[index] for k, v in errors.se.items()}
        c = cells if index is None else errors.cells[index].sum()
        return {k: v.sum(0) / max(c, 1.0) for k, v in se.items()}

    mse = curves()
    skill = _skill(mse['model'], mse['persistence'], mse['trailing'])
    shuffled = None
    if errors.se['shuffled'].any():
        shuffled = _skill(mse['shuffled'], mse['persistence'], mse['trailing'])

    def boot(index):
        c = curves(index)
        s = _skill(c['model'], c['persistence'], c['trailing'])
        gain = np.nan
        if shuffled is not None:
            gain = np.nanmean(s) - np.nanmean(
                _skill(c['shuffled'], c['persistence'], c['trailing']))
        return np.concatenate([[np.nanmean(s), gain], s])

    ci = _bootstrap(boot, n, n_boot, rng)
    spread = None
    if samples > 1:
        with np.errstate(divide='ignore', invalid='ignore'):
            spread = np.sqrt(mse['spread'] * (samples + 1) / samples / mse['model'])
    features = {}
    rows = max(errors.rows, 1.0)
    for h in (FEATURE_HORIZONS if errors.rows else ()):
        if h <= horizon:
            f = {k: v[h - 1] / rows for k, v in errors.feature.items()}
            features[f'h{h}'] = _r(_skill(f['model'], f['persistence'], f['trailing']), 4)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {
            'skill_mean': _r(np.nanmean(skill)),
            'skill_mean_ci95': _r(ci[:, 0]),
            'skill': _r(skill),
            'skill_ci95_low': _r(ci[0, 2:]),
            'skill_ci95_high': _r(ci[1, 2:]),
            'action_gain': (_r(np.nanmean(skill) - np.nanmean(shuffled))
                            if shuffled is not None else None),
            'action_gain_ci95': _r(ci[:, 1]) if shuffled is not None else None,
            'shuffled_action_skill': _r(shuffled) if shuffled is not None else None,
            'sample_skill': _r(_skill(mse['sample'], mse['persistence'], mse['trailing'])),
            'u_persistence': _r(np.sqrt(mse['model'] / mse['persistence'])),
            'u_trailing': _r(np.sqrt(mse['model'] / mse['trailing'])),
            'rmse': _r(np.sqrt(mse['model'])),
            'rmse_persistence': _r(np.sqrt(mse['persistence'])),
            'rmse_trailing': _r(np.sqrt(mse['trailing'])),
            'spread_ratio': _r(spread) if spread is not None else None,
            'filter_rmse': _r(np.sqrt(errors.filter_se.sum() / max(cells, 1.0))),
            'feature_skill': features,
        }


def summarize_reward(errors: RewardErrors, n_boot: int, rng) -> Optional[dict]:
    n, horizon = errors.count.shape
    if errors.count.sum() == 0:
        return None

    def curves(index=None):
        se = {k: v if index is None else v[index] for k, v in errors.se.items()}
        count = (errors.count if index is None else errors.count[index]).sum(0)
        with np.errstate(divide='ignore', invalid='ignore'):
            return {k: v.sum(0) / count for k, v in se.items()}

    mse = curves()
    skill = _skill(mse['model'], mse['last'], mse['trailing'])

    def boot(index):
        c = curves(index)
        s = _skill(c['model'], c['last'], c['trailing'])
        return np.concatenate([[np.nanmean(s)], s])

    ci = _bootstrap(boot, n, n_boot, rng)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {
            'skill_mean': _r(np.nanmean(skill)),
            'skill_mean_ci95': _r(ci[:, 0]),
            'skill': _r(skill),
            'skill_ci95_low': _r(ci[0, 1:]),
            'skill_ci95_high': _r(ci[1, 1:]),
            'rmse': _r(np.sqrt(mse['model'])),
            'rmse_last': _r(np.sqrt(mse['last'])),
            'rmse_trailing': _r(np.sqrt(mse['trailing'])),
            'scored': int(errors.count[:, 0].sum()),
        }


def summarize(joint: StateErrors, local: StateErrors, reward: RewardErrors,
              samples: int, n_boot: int, seed: int) -> Dict[str, Optional[dict]]:
    rng = np.random.default_rng(seed)
    return {
        'joint': summarize_state(joint, samples, n_boot, rng),
        'local': summarize_state(local, samples, n_boot, rng),
        'reward': summarize_reward(reward, n_boot, rng),
    }


def _take_state(errors: StateErrors, index) -> StateErrors:
    """The windows in ``index``. Feature sums cannot be split by window."""
    out = StateErrors(len(index), errors.se['model'].shape[1], errors.feature['model'].shape[1])
    out.se = {k: v[index] for k, v in errors.se.items()}
    out.cells = errors.cells[index]
    out.filter_se = errors.filter_se[index]
    return out


def _take_reward(errors: RewardErrors, index) -> RewardErrors:
    out = RewardErrors(len(index), errors.count.shape[1])
    out.se = {k: v[index] for k, v in errors.se.items()}
    out.count = errors.count[index]
    return out


def summarize_groups(joint: StateErrors, local: StateErrors, reward: RewardErrors,
                     groups, samples: int, n_boot: int, seed: int) -> Dict[str, dict]:
    """``summarize`` separately for each value of ``groups`` (one per window)."""
    groups = np.asarray(groups)
    out = {}
    for g in np.unique(groups):
        index = np.flatnonzero(groups == g)
        out[str(g)] = dict(
            windows=int(len(index)),
            **summarize(_take_state(joint, index), _take_state(local, index),
                        _take_reward(reward, index), samples, n_boot, seed))
    return out
