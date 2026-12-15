"""Episode CSVs -> the learner's replay view, and forecast windows over it.

Replay convention (``ma_dreamer_*`` learners): index ``t`` = ``group_step``
holds the observation ``s_t``, the action ``a_{t-1}`` that produced it and
``present[t]``. A worker pushes the transition at tick ``t`` only if it
was active at ``t`` and also at its previous tick, and if the BBR probe did
not override that previous tick's cwnd. The CSV row at tick ``t`` logs
``s_t``, ``r_t`` and the multiplier chosen at ``t``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


def probe_locked(t_s: np.ndarray, active: np.ndarray, probe: dict) -> np.ndarray:
    """Replay ``BbrProbe.decide`` on the logged clock: True where it held cwnd.

    The probe starts on the flow's first active tick and then every
    ``interval_s`` (start to start). It holds for ``duration_s``, and the
    restoring tick is locked as well.
    """
    locked = np.zeros(len(t_s), dtype=bool)
    if not probe:
        return locked
    interval, duration = probe['interval_s'], probe['duration_s']
    in_probe, started, last_start = False, 0.0, -np.inf
    for i in np.flatnonzero(active):
        now = float(t_s[i])
        if in_probe:
            locked[i] = True
            if now - started >= duration:
                in_probe = False
        elif now - last_start >= interval:
            in_probe, started, last_start = True, now, now
            locked[i] = True
    return locked


def load_episode(agent_paths: Dict[int, str], team_path: Optional[str],
                 state_dim: int, max_agents: int,
                 from_multiplier: Callable[[np.ndarray], np.ndarray],
                 probe: Optional[dict] = None) -> Optional[dict]:
    """Aligned ``S [T,A,D]``, ``A [T,A]`` (a_{t-1}), ``M [T,A]``, ``G [T]``.

    ``G`` is the team reward the joint reward head is trained on: the mean
    ``final_reward`` over the flows of a joint-complete tick, NaN elsewhere.
    """
    state_cols = [f's{i}' for i in range(state_dim)]
    flows = {}
    for agent, path in agent_paths.items():
        if agent >= max_agents:
            continue
        try:
            frame = pd.read_csv(path, usecols=['t_s', 'group_step', 'cwnd_mult']
                                + state_cols)
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
            continue
        frame = frame.dropna()
        if len(frame) >= 2:
            flows[agent] = frame
    if not flows:
        return None

    length = int(max(f.group_step.max() for f in flows.values())) + 1
    states = np.zeros((length, max_agents, state_dim), np.float32)
    actions = np.zeros((length, max_agents), np.float32)
    present = np.zeros((length, max_agents), bool)
    for agent, frame in flows.items():
        mult = frame.cwnd_mult.to_numpy(np.float64)
        active = mult > 0.0
        locked = probe_locked(frame.t_s.to_numpy(np.float64), active, probe or {})
        action = np.where(active, from_multiplier(np.where(active, mult, 1.0)), 0.0)
        pushed = np.zeros(len(frame), bool)
        pushed[1:] = active[1:] & active[:-1] & ~locked[:-1]
        previous = np.zeros(len(frame))
        previous[1:] = action[:-1]
        rows = pd.DataFrame({'g': frame.group_step.to_numpy(int), 'row': np.arange(len(frame))})
        rows = rows[pushed].drop_duplicates('g', keep='last')   # later push wins
        g, r = rows.g.to_numpy(), rows.row.to_numpy()
        ok = (g >= 0) & (g < length)
        g, r = g[ok], r[ok]
        states[g, agent] = frame[state_cols].to_numpy(np.float32)[r]
        actions[g, agent] = previous[r]
        present[g, agent] = True

    team = np.full(length, np.nan, np.float32)
    if team_path:
        try:
            rc = pd.read_csv(team_path, usecols=['group_step', 'joint_complete', 'final_reward'])
            rc = rc[(rc.joint_complete == 1) & np.isfinite(rc.final_reward)]
            mean = rc.groupby('group_step').final_reward.mean()
            idx = mean.index.to_numpy(int)
            ok = (idx >= 0) & (idx < length)
            team[idx[ok]] = mean.to_numpy(np.float32)[ok]
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
            pass
    return {'S': states, 'A': actions, 'M': present, 'G': team}


def window_starts(present: np.ndarray, horizon: int, min_context: int) -> np.ndarray:
    """Forecast origins ``t0`` with a fixed, non-empty flow set over
    ticks ``[t0 - min_context, t0 + horizon)``.

    ``t0 - 1`` is the last observed tick and ``t0 - 1 + h`` the target at
    horizon ``h``. Joins, leaves, missed ticks and probe gaps all change the
    membership code, so a window never spans one.
    """
    code = (present.astype(np.int64) << np.arange(present.shape[1])).sum(-1)
    change = np.flatnonzero(np.diff(code)) + 1
    bounds = np.concatenate([[0], change, [len(code)]])
    out = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if code[lo] == 0:
            continue
        first, last = lo + min_context, hi - horizon
        if last >= first:
            out.append(np.arange(first, last + 1))
    return np.concatenate(out) if out else np.zeros(0, int)


def sample_windows(episodes: List[dict], n: int, context: int, horizon: int,
                   min_context: int, seed: int, per_flows: Optional[int] = None
                   ) -> Optional[dict]:
    """Up to ``n`` windows drawn uniformly from every valid origin, or, with
    ``per_flows``, up to that many for each number of flows present.

    Arrays are ``[N, L, ...]`` with ``L = context + horizon``. Ticks before
    the episode starts are zero-padded and absent. ``start`` is the first
    context index after the last tick with no flow present.
    """
    candidates, counts = [], []
    for e, ep in enumerate(episodes):
        starts = window_starts(ep['M'], horizon, min_context)
        candidates += [(e, int(t)) for t in starts]
        counts.append(ep['M'][starts - 1].sum(-1) if len(starts) else np.zeros(0, int))
    if not candidates:
        return None
    counts = np.concatenate(counts)
    rng = np.random.default_rng(seed)
    if per_flows:
        pick = np.concatenate([
            rng.choice(np.flatnonzero(counts == k),
                       size=min(per_flows, int((counts == k).sum())), replace=False)
            for k in np.unique(counts)])
    else:
        pick = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    pick.sort()
    length = context + horizon
    out = {k: [] for k in ('x', 'a', 'm', 'g', 'start', 'episode', 't0')}
    for i in pick:
        e, t0 = candidates[i]
        ep = episodes[e]
        lo = t0 - context
        pad = max(0, -lo)

        def cut(value, fill=0):
            part = value[max(lo, 0):t0 + horizon]
            if not pad:
                return part
            head = np.full((pad,) + part.shape[1:], fill, part.dtype)
            return np.concatenate([head, part])

        m = cut(ep['M'])
        empty = np.flatnonzero(~m[:context].any(-1))
        out['x'].append(cut(ep['S']))
        out['a'].append(cut(ep['A']))
        out['m'].append(m)
        out['g'].append(cut(ep['G'], np.nan))
        out['start'].append(int(empty[-1] + 1) if len(empty) else 0)
        out['episode'].append(e)
        out['t0'].append(int(t0))
    windows = {k: np.stack(v) if k in ('x', 'a', 'm', 'g') else np.asarray(v)
               for k, v in out.items()}
    windows['members'] = windows['m'][:, context - 1]
    windows['candidates'] = len(candidates)
    windows['candidates_by_flows'] = {str(k): int((counts == k).sum()) for k in np.unique(counts)}
    return windows
