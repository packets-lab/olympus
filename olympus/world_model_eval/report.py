"""Summary table, CSV and PDF for a set of world-model evaluations."""

from __future__ import annotations

import csv
import math
from typing import List

ROWS = [
    # (csv column, header, getter)
    ('run', 'run', lambda r: r['run']),
    ('implementation', 'impl', lambda r: r['implementation'].replace('ma_dreamer_', '')),
    ('state', 'state', lambda r: r['state']),
    ('checkpoint', 'ckpt', lambda r: r['checkpoint_tag']),
    ('data', 'data', lambda r: r.get('data_run') or 'own'),
    ('episodes', 'eps', lambda r: r['episodes_used']),
    ('windows', 'win', lambda r: r['windows']),
    ('learner_step', 'updates', lambda r: f"{r['learner_step'] / 1000:.1f}k"),
    ('joint_skill', 'JOINT', lambda r: r['joint']['skill_mean']),
    ('joint_skill_lo', None, lambda r: r['joint']['skill_mean_ci95'][0]),
    ('joint_skill_hi', None, lambda r: r['joint']['skill_mean_ci95'][1]),
    ('joint_h1', 'h1', lambda r: _at(r['joint']['skill'], 1)),
    ('joint_h15', 'h15', lambda r: _at(r['joint']['skill'], 15)),
    ('joint_h30', 'h30', lambda r: _at(r['joint']['skill'], 30)),
    ('action_gain', 'act', lambda r: r['joint'].get('action_gain')),
    ('local_skill', 'local', lambda r: r['local']['skill_mean']),
    ('reward_skill', 'reward', lambda r: (r['reward'] or {}).get('skill_mean')),
    ('joint_u_persistence_h1', None, lambda r: _at(r['joint']['u_persistence'], 1)),
    ('joint_spread_ratio_h15', None, lambda r: _at(r['joint']['spread_ratio'], 15)),
    ('joint_filter_rmse', None, lambda r: r['joint']['filter_rmse']),
    ('local_filter_rmse', None, lambda r: r['local']['filter_rmse']),
    ('imagination_horizon', None, lambda r: r['imagination_horizon']),
]


def latest(results: List[dict]) -> List[dict]:
    """The most-trained scored checkpoint of each (run, data run)."""
    best = {}
    for r in results:
        key = (r['run'], r.get('data_run'))
        if key not in best or r['learner_step'] > best[key]['learner_step']:
            best[key] = r
    return [r for r in results if best[(r['run'], r.get('data_run'))] is r]


def curves(results: List[dict]):
    """``{(run, data run): [results by learner step]}`` for runs with >= 2 points."""
    by_run = {}
    for r in results:
        by_run.setdefault((r['run'], r.get('data_run')), []).append(r)
    return {k: sorted(v, key=lambda r: r['learner_step'])
            for k, v in by_run.items() if len(v) > 1}


def matched_budget(by_run) -> int:
    """Largest learner-update count that every curve reaches."""
    return min(rs[-1]['learner_step'] for rs in by_run.values())


def interpolate(rs, budget, getter):
    """Linear interpolation of ``getter`` at ``budget`` updates, None outside the curve."""
    points = [(r['learner_step'], getter(r)) for r in rs if getter(r) is not None]
    if not points or not points[0][0] <= budget <= points[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= budget <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (budget - x0) / (x1 - x0)
    return points[-1][1]


def _at(values, h):
    return values[h - 1] if values and len(values) >= h else None


def _fmt(v):
    if v is None:
        return '—'
    if isinstance(v, float):
        return '—' if not math.isfinite(v) else f'{v:+.2f}'
    return str(v)


def write_csv(results: List[dict], path):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([c for c, _, _ in ROWS])
        for r in results:
            writer.writerow([g(r) for _, _, g in ROWS])


def table(results: List[dict]) -> str:
    """Terminal table, best joint skill first."""
    shown = [(h, g) for _, h, g in ROWS if h]
    lines = []
    for r in results:
        cells = [_fmt(g(r)) for _, g in shown]
        lo, hi = r['joint']['skill_mean_ci95']
        i = [h for h, _ in shown].index('JOINT')
        cells[i] = f'{cells[i]} [{_fmt(lo)},{_fmt(hi)}]'
        lines.append(cells)
    head = [h for h, _ in shown]
    head[head.index('JOINT')] = 'JOINT skill [95% CI]'
    widths = [max(len(head[c]), *(len(l[c]) for l in lines)) for c in range(len(head))]
    text = ['  '.join(h.ljust(w) for h, w in zip(head, widths)),
            '  '.join('-' * w for w in widths)]
    text += ['  '.join(c.ljust(w) for c, w in zip(l, widths)) for l in lines]
    return '\n'.join(text)


# ── PDF ──────────────────────────────────────────────────────────────────────

INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, AXIS, SURFACE = '#e1e0d9', '#c3c2b7', '#fcfcfb'
JOINT, LOCAL, REWARD = '#2a78d6', '#eb6834', '#1baf7a'


def _style(plt):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 8, 'axes.edgecolor': AXIS,
        'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'text.color': INK, 'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'pdf.fonttype': 42})


def _label(r, multi_ckpt):
    name = r['run'].replace('ma_dreamer_', '')
    tag = f' @{r["checkpoint_tag"]}' if multi_ckpt else ''
    data = f' on {r["data_run"].replace("ma_dreamer_", "")}' if r.get('data_run') else ''
    return f'{name} ({r["implementation"].replace("ma_dreamer_", "")}, {r["state"]}){tag}{data}'


FAMILIES = (('flat', 'flat (concatenated joint state)', LOCAL, 's'),)


def _family(r):
    return 'flat'


def _episodes_note(results):
    """Which held-out episodes the scores come from."""
    if any(r.get('data_run') for r in results):
        return ('on held-out episodes: another run\'s episodes (named after "on"), '
                'which the model never trained on')
    return 'on episodes that began after the checkpoint was written'


def _summary_page(plt, results, title, key='joint'):
    """Headline skill per run and skill by horizon, coloured by world-model family.

    ``key`` is ``'joint'`` (state forecast) or ``'reward'`` (team-reward forecast)."""
    import numpy as np

    def m(r):
        return r.get(key) or {}

    results = [r for r in results if m(r).get('skill_mean') is not None]
    if not results:
        return None
    reward = key == 'reward'
    multi = len({r['run'] for r in results}) < len(results)
    order = sorted(results, key=lambda r: m(r)['skill_mean'])
    present = [f for f in FAMILIES if any(_family(r) == f[0] for r in results)]
    style = {key: (color, marker) for key, _, color, marker in FAMILIES}
    height = max(3.4, 1.4 + 0.24 * len(order))
    fig, (ax_rank, ax_h) = plt.subplots(
        1, 2, figsize=(12, height), gridspec_kw={'width_ratios': [1.15, 1], 'wspace': 0.12})

    # (a) mean skill over the horizon, ranked, with the 95% bootstrap interval
    ys = np.arange(len(order))
    for y, r in zip(ys, order):
        color, marker = style[_family(r)]
        lo, hi = m(r)['skill_mean_ci95']
        if lo is not None and hi is not None:
            ax_rank.plot([lo, hi], [y, y], color=color, lw=2, alpha=0.4,
                         solid_capstyle='round')
        v = m(r)['skill_mean']
        ax_rank.plot([v], [y], marker, color=color, ms=7, mec=SURFACE, mew=1.2)
        ax_rank.annotate(f'{v:+.2f}', (hi if hi is not None else v, y), xytext=(5, 0),
                         textcoords='offset points', va='center', fontsize=7, color=INK2)
    ax_rank.axvline(0, color=AXIS, lw=1, zorder=0)
    ends = [v for r in order for v in (*m(r)['skill_mean_ci95'], m(r)['skill_mean'])
            if v is not None] + [0.0]
    span = max(ends) - min(ends)
    ax_rank.set_xlim(min(ends) - 0.05 * span, max(ends) + 0.18 * span)   # room for labels
    ax_rank.set_yticks(ys)
    # The data run is in the title, so labels only mark the row scored on its own
    # held-out episodes when a common data run is used.
    common = any(r.get('data_run') for r in results)
    one_data_run = len({r.get('data_run') for r in results if r.get('data_run')}) <= 1

    def short(r):
        text = _label(dict(r, data_run=None) if one_data_run else r, multi)
        return text + ('  [own held-out]' if common and not r.get('data_run') else '')

    ax_rank.set_yticklabels([short(r) for r in order], fontsize=7, color=INK2)
    ax_rank.grid(axis='y', visible=False)
    ax_rank.set_ylim(-0.7, len(order) - 0.3)
    ax_rank.set_xlabel(('team-reward' if reward else 'world-model')
                       + ' skill (mean over h = 1..H)')
    ax_rank.set_title('(a) Team-reward forecast skill' if reward
                      else '(a) Imagination-model forecast skill', loc='left',
                      fontsize=9, color=INK)

    # (b) skill by horizon: each run thin, the family median bold
    for fam, name, color, marker in present:
        curves = [m(r)['skill'] for r in results if _family(r) == fam]
        curves = np.array([[np.nan if v is None else v for v in c] for c in curves])
        h = np.arange(1, curves.shape[1] + 1)
        for c in curves:
            ax_h.plot(h, c, color=color, lw=0.8, alpha=0.35)
        median = np.nanmedian(curves, axis=0)
        ax_h.plot(h, median, color=color, lw=2.2, label=f'{name} — median of {len(curves)}')
        ax_h.annotate(name.split(' ')[0], (h[-1], median[-1]), xytext=(4, 0),
                      textcoords='offset points', va='center', fontsize=7.5, color=INK2)
    ax_h.axhline(0, color=AXIS, lw=1, zorder=0)
    ax_h.set_xlabel('forecast horizon (ticks)')
    ax_h.set_ylabel('team-reward skill' if reward else 'skill')
    ax_h.set_title('(b) Skill by horizon (thin: individual runs)', loc='left',
                   fontsize=9, color=INK)
    low = np.nanmin([v for r in results for v in m(r)['skill'] if v is not None])
    ax_h.set_ylim(max(low, -1.0) - 0.05, 1.0)

    handles = [plt.Line2D([], [], color=color, marker=marker, lw=2.2, ms=6, mec=SURFACE,
                          label=name) for fam, name, color, marker in present]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), fontsize=8)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    episodes = (_episodes_note(results))
    if reward:
        what = ('skill = 1 − MSE_model / min(MSE_last reward, MSE_trailing-16 mean) of the '
                'joint world model\'s team-reward forecast: 30-tick open-loop rollouts on the '
                'recorded actions, mean of 16 sampled rollouts,\n')
    else:
        what = ('skill = 1 − MSE_model / min(MSE_persistence, MSE_trailing-16 mean) of the '
                'joint (imagination) world model: 30-tick open-loop forecasts on the recorded '
                'actions, mean of 16 sampled rollouts,\n')
    fig.text(0.01, 0.01,
             what + episodes + '. 0 = no better than the better naive forecast, 1 = perfect.',
             fontsize=6.5, color=MUTED, linespacing=1.4)
    fig.subplots_adjust(left=0.27, right=0.95, top=1 - 0.8 / height,
                        bottom=0.95 / height)
    return fig


def _ranked_page(plt, results, title):
    order = sorted(results, key=lambda r: r['joint']['skill_mean'])
    multi = len({r['run'] for r in results}) < len(results)
    labels = [_label(r, multi) for r in order]
    panels = [
        ('Joint (imagination) model\nstate skill, mean h=1..H', JOINT,
         lambda r: r['joint']['skill_mean'], lambda r: r['joint']['skill_mean_ci95']),
        ('Local (execution) model\nstate skill, mean h=1..H', LOCAL,
         lambda r: r['local']['skill_mean'], lambda r: r['local']['skill_mean_ci95']),
        ('Joint model\nteam-reward skill', REWARD,
         lambda r: (r['reward'] or {}).get('skill_mean'),
         lambda r: (r['reward'] or {}).get('skill_mean_ci95')),
        ('Action gain\n(true − shuffled actions)', JOINT,
         lambda r: r['joint'].get('action_gain'),
         lambda r: r['joint'].get('action_gain_ci95')),
    ]
    height = 1.6 + 0.28 * len(order)
    fig, axes = plt.subplots(1, len(panels), figsize=(13, height), sharey=True,
                             gridspec_kw={'wspace': 0.08})
    ys = list(range(len(order)))
    for ax, (name, color, value, ci) in zip(axes, panels):
        for y, r in zip(ys, order):
            v, c = value(r), ci(r)
            if v is None:
                ax.text(0, y, 'n/a', color=MUTED, va='center', ha='center', fontsize=7)
                continue
            if c and None not in c:
                ax.plot(c, [y, y], color=color, lw=1.5, alpha=0.45, solid_capstyle='round')
            ax.plot([v], [y], 'o', color=color, ms=5.5, mec=SURFACE, mew=1.2)
            ax.annotate(f'{v:+.2f}', (v, y), xytext=(0, 5), textcoords='offset points',
                        ha='center', fontsize=6.5, color=INK2)
        ax.axvline(0, color=AXIS, lw=1, zorder=0)
        ax.set_title(name, fontsize=8.5, color=INK, loc='left')
        ax.grid(axis='y', visible=False)
        ax.set_ylim(-0.7, len(order) - 0.3)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=7.5, color=INK2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10, color=INK)
    fig.text(0.01, 0.005,
             'skill = 1 − MSE_model / min(MSE_persistence, MSE_trailing-16 mean); 0 = no better '
             'than the better naive forecast, 1 = perfect. '
             'Each model is scored ' + _episodes_note(results) + '.',
             fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.3, right=0.99, top=1 - 0.75 / height, bottom=0.55 / height)
    return fig


def _horizon_page(plt, results, title):
    multi = len({r['run'] for r in results}) < len(results)
    n = len(results)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.3 * rows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    parts = (('joint', 'joint'), ('local', 'local'), ('reward', 'reward'))
    lo = min(min(v for v in (r[k] or {}).get('skill') or [] if v is not None)
             for r in results for k in ('joint', 'local'))
    for ax, r in zip(axes.flat, results):
        h = list(range(1, len(r['joint']['skill']) + 1))
        ax.fill_between(h, r['joint']['skill_ci95_low'], r['joint']['skill_ci95_high'],
                        color=JOINT, alpha=0.15, lw=0)
        ax.plot(h, r['joint']['skill'], color=JOINT, lw=1.6, label='joint model')
        ax.plot(h, r['local']['skill'], color=LOCAL, lw=1.6, label='local model')
        reward = (r['reward'] or {}).get('skill')
        if reward:
            ax.plot(h, [math.nan if v is None else v for v in reward], color=REWARD,
                    lw=1.6, label='joint model, team reward')
        ax.axhline(0, color=AXIS, lw=1, zorder=0)
        ax.axvline(r['imagination_horizon'], color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(_label(r, multi), fontsize=7, color=INK2, loc='left')
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('forecast horizon (ticks)')
    for ax in axes[:, 0]:
        ax.set_ylabel('skill')
    floor = max(lo, -1.0) - 0.05
    axes[0, 0].set_ylim(floor, 1.0)
    # The shared axis stops at -1; say so where a curve leaves it.
    for ax, r in zip(axes.flat, results):
        notes = []
        for key, name in parts:
            block = r[key] or {}
            values = [v for v in block.get('skill') or [] if v is not None]
            if values and min(values) < floor:
                worst = min(values)
                notes.append(f'{name} below axis: min {worst:+.2f} '
                             f'(h{block["skill"].index(worst) + 1}), '
                             f'mean {block["skill_mean"]:+.2f}')
        if notes:
            ax.text(0.98, 0.04, '\n'.join(notes), transform=ax.transAxes, ha='right',
                    va='bottom', fontsize=6.5, color=INK2,
                    bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle='round,pad=0.3'))
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=3, fontsize=8)
    fig.suptitle(title + ' — skill by horizon (dashed: training imagination horizon)',
                 x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _short(run):
    return run.replace('ma_dreamer_', '').split('-')[-1]


def _steps_page(plt, results, title):
    """Skill against learner updates on one axis, and at a matched budget."""
    by_run = curves(results)
    if not by_run:
        return None
    budget = matched_budget(by_run)
    style = {key: (color, marker) for key, _, color, marker in FAMILIES}
    n_rows = len(by_run)
    height = 6.3 + 0.24 * n_rows
    fig = plt.figure(figsize=(12, height))
    # (a) on top with a right margin for direct labels, (b) below it.
    top_h = 3.6 / height
    ax = fig.add_axes([0.07, 1 - 0.55 / height - top_h, 0.76, top_h])
    b_h = (0.24 * n_rows + 0.2) / height
    ax_b = fig.add_axes([0.27, 0.75 / height, 0.56, b_h])

    # (a) every scored checkpoint, x = learner updates
    ends = []
    for (run, data), rs in by_run.items():
        r0 = rs[0]
        color, marker = style[_family(r0)]
        x = [r['learner_step'] / 1000 for r in rs]
        y = [r['joint']['skill_mean'] for r in rs]
        ax.plot(x, y, color=color, lw=1.4, alpha=0.85, marker=marker, ms=3.2,
                mec=SURFACE, mew=0.6)
        ends.append([y[-1], x[-1], f'{_short(run)} {r0["state"]}', color])
    ax.axhline(0, color=AXIS, lw=1, zorder=0)
    ax.axvline(budget / 1000, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.annotate(f'matched budget\n{budget / 1000:.1f}k', (budget / 1000, 1.0),
                xycoords=('data', 'axes fraction'), xytext=(3, -2),
                textcoords='offset points', va='top', fontsize=6.5, color=MUTED)
    ax.set_xlabel('learner updates (thousands; one update = one batch of 128 sequences)')
    ax.set_ylabel('world-model skill (mean over h = 1..H)')
    ax.set_title('(a) Imagination-model skill over training', loc='left',
                 fontsize=9, color=INK)
    # Label each curve at its last checkpoint; nudge a label up while it would
    # sit on one already placed near the same x.
    lo, hi = ax.get_ylim()
    x_lo, x_hi = ax.get_xlim()
    gap, reach = 0.05 * (hi - lo), 0.16 * (x_hi - x_lo)
    placed = []
    for y, x, label, color in sorted(ends):
        ly = y
        while any(abs(x - px) < reach and abs(ly - py) < gap for px, py in placed):
            ly += gap / 2
        placed.append((x, ly))
        ax.annotate(label, xy=(x, y), xytext=(x + 0.008 * (x_hi - x_lo), ly),
                    textcoords='data', va='center', fontsize=6.5, color=INK2,
                    annotation_clip=False)
    ax.set_xlim(x_lo, x_hi + 0.12 * (x_hi - x_lo))

    # (b) every run interpolated at the matched budget
    rows = []
    for (run, data), rs in by_run.items():
        v = interpolate(rs, budget, lambda r: r['joint']['skill_mean'])
        if v is None:
            continue
        lo_ci = interpolate(rs, budget, lambda r: r['joint']['skill_mean_ci95'][0])
        hi_ci = interpolate(rs, budget, lambda r: r['joint']['skill_mean_ci95'][1])
        rows.append((v, lo_ci, hi_ci, rs[0]))
    rows.sort(key=lambda row: row[0])
    for i, (v, lo_ci, hi_ci, r) in enumerate(rows):
        color, marker = style[_family(r)]
        if lo_ci is not None and hi_ci is not None:
            ax_b.plot([lo_ci, hi_ci], [i, i], color=color, lw=2, alpha=0.4,
                      solid_capstyle='round')
        ax_b.plot([v], [i], marker, color=color, ms=6.5, mec=SURFACE, mew=1.2)
        ax_b.annotate(f'{v:+.2f}', (hi_ci if hi_ci is not None else v, i), xytext=(5, 0),
                      textcoords='offset points', va='center', fontsize=7, color=INK2)
    ax_b.axvline(0, color=AXIS, lw=1, zorder=0)
    ax_b.set_yticks(range(len(rows)))
    ax_b.set_yticklabels([f'{_short(r["run"])} ({r["implementation"].replace("ma_dreamer_", "")}, '
                          f'{r["state"]})' for *_, r in rows], fontsize=7, color=INK2)
    ax_b.grid(axis='y', visible=False)
    if rows:
        ends_b = [e for v, l, h, _ in rows for e in (v, l, h) if e is not None] + [0.0]
        span = max(ends_b) - min(ends_b)
        ax_b.set_xlim(min(ends_b) - 0.05 * span, max(ends_b) + 0.2 * span)
    ax_b.set_xlabel('world-model skill (mean over h = 1..H)')
    ax_b.set_title(f'(b) At a matched budget of {budget / 1000:.1f}k learner updates',
                   loc='left', fontsize=9, color=INK)

    single = sorted({_short(r['run']) for r in results
                     if (r['run'], r.get('data_run')) not in by_run})
    handles = [plt.Line2D([], [], color=color, marker=marker, lw=1.4, ms=5, mec=SURFACE,
                          label=name) for key, name, color, marker in FAMILIES
               if any(_family(r) == key for r in results)]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), fontsize=8)
    fig.suptitle(title + ' — normalised by learner updates', x=0.01, ha='left',
                 fontsize=10.5, color=INK)
    import textwrap
    note = ('Each checkpoint is scored on episodes that began after it was written. (b) '
            'interpolates linearly between a run\'s scored checkpoints at the largest update '
            'count every run reached.'
            + (f' Runs with a single scored checkpoint are not shown: {", ".join(single)}.'
               if single else ''))
    fig.text(0.01, 0.12 / height, '\n'.join(textwrap.wrap(note, 190)),
             fontsize=6.5, color=MUTED, linespacing=1.4)
    return fig


def _training_page(plt, results):
    by_run = curves(results)
    if not by_run:
        return None
    n = len(by_run)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    # One learner-update axis for every panel so runs line up at equal budgets;
    # skill is capped at -1 like the horizon page, with a note where it goes lower.
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.6 * rows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    floor = -1.05
    parts = (('joint', JOINT, 'joint state'), ('local', LOCAL, 'local state'),
             ('reward', REWARD, 'team reward'))
    for ax, ((run, data), rs) in zip(axes.flat, by_run.items()):
        x = [r['learner_step'] / 1000 for r in rs]
        notes = []
        for key, color, name in parts:
            y = [(r[key] or {}).get('skill_mean') for r in rs]
            if all(v is None for v in y):
                continue
            y = [math.nan if v is None else v for v in y]
            ax.plot(x, y, color=color, lw=1.6, marker='o', ms=3.5, label=name)
            known = [(v, xi) for v, xi in zip(y, x) if not math.isnan(v)]
            worst, at = min(known)
            if worst < floor:
                notes.append(f'{name} below axis: min {worst:+.2f} at {at:.0f}k')
        if notes:
            ax.text(0.98, 0.04, '\n'.join(notes), transform=ax.transAxes, ha='right',
                    va='bottom', fontsize=6.5, color=INK2,
                    bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle='round,pad=0.3'))
        ax.axhline(0, color=AXIS, lw=1, zorder=0)
        family = 'flat'
        ax.set_title(f'{run.replace("ma_dreamer_", "")} ({family}, {rs[0]["state"]})'
                     + (f' on {data}' if data else ''), fontsize=7.5, color=INK2, loc='left')
    axes[0, 0].set_ylim(floor, 1.0)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for c in range(cols):
        last = max(r for r in range(rows) if r * cols + c < n)
        axes[last, c].set_xlabel('learner updates (thousands)')
        axes[last, c].xaxis.set_tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel('mean skill, h=1..H')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=3, fontsize=8)
    fig.suptitle('World-model skill over training, by run (shared learner-update axis)',
                 x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# ── skill by number of flows ────────────────────────────────────────────────

def _flow_counts(flow_results):
    return sorted({int(k) for r in flow_results for k in r['by_flows']})


def _flow_order(flow_results):
    def mean(r):
        values = [v['joint']['skill_mean'] for v in r['by_flows'].values()
                  if v['joint']['skill_mean'] is not None]
        return sum(values) / len(values) if values else -9e9
    return sorted(flow_results, key=mean, reverse=True)


def flows_table(flow_results: List[dict]) -> str:
    ks = _flow_counts(flow_results)
    head = ['run', 'impl', 'state'] + [f'{k} flow{"s" * (k > 1)}' for k in ks]
    lines = []
    for r in _flow_order(flow_results):
        cells = [r['run'], _family(r), r['state']]
        for k in ks:
            v = r['by_flows'].get(str(k))
            if v is None:
                cells.append('—')
                continue
            lo, hi = v['joint']['skill_mean_ci95']
            cells.append(f'{_fmt(v["joint"]["skill_mean"])} [{_fmt(lo)},{_fmt(hi)}] '
                         f'n={v["windows"]}')
        lines.append(cells)
    widths = [max(len(head[c]), *(len(l[c]) for l in lines)) for c in range(len(head))]
    text = ['  '.join(h.ljust(w) for h, w in zip(head, widths)),
            '  '.join('-' * w for w in widths)]
    return '\n'.join(text + ['  '.join(c.ljust(w) for c, w in zip(l, widths)) for l in lines])


def write_flows_csv(flow_results: List[dict], path):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['run', 'implementation', 'state', 'checkpoint', 'data', 'flows',
                         'windows', 'joint_skill', 'joint_skill_lo', 'joint_skill_hi',
                         'local_skill', 'local_skill_lo', 'local_skill_hi', 'action_gain',
                         'reward_skill', 'learner_step'])
        for r in _flow_order(flow_results):
            for k, v in sorted(r['by_flows'].items(), key=lambda kv: int(kv[0])):
                j, l = v['joint'], v['local']
                writer.writerow([r['run'], r['implementation'], r['state'], r['checkpoint_tag'],
                                 r.get('data_run') or 'own', k, v['windows'], j['skill_mean'],
                                 *j['skill_mean_ci95'], l['skill_mean'], *l['skill_mean_ci95'],
                                 j.get('action_gain'), (v['reward'] or {}).get('skill_mean'),
                                 r['learner_step']])


def _flows_summary_page(plt, flow_results, title):
    """Skill against the number of flows: each run thin, each family's median bold."""
    if not flow_results:
        return None
    import numpy as np

    ks = _flow_counts(flow_results)

    def flow_skill(r, k, key):
        block = (r['by_flows'].get(str(k)) or {}).get(key) or {}
        value = block.get('skill_mean')
        return np.nan if value is None else value

    panels = [('joint', '(a) Joint (imagination) model, state'),
              ('local', '(b) Local (execution) model, state')]
    if any(not math.isnan(flow_skill(r, k, 'reward')) for r in flow_results for k in ks):
        panels.append(('reward', '(c) Joint model, team reward'))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.0), sharey=True,
                             gridspec_kw={'wspace': 0.1})
    floor = -1.05
    present = [f for f in FAMILIES if any(_family(r) == f[0] for r in flow_results)]
    clipped = set()
    for ax, (key, name) in zip(axes, panels):
        medians = {}
        for fam, label, color, marker in present:
            runs = [r for r in flow_results if _family(r) == fam]
            grid = np.array([[flow_skill(r, k, key) for k in ks] for r in runs], dtype=float)
            for row, r in zip(grid, runs):
                if np.nanmin(row) < floor:
                    clipped.add(_short(r['run']) + ('' if key == 'joint' else f' ({key})'))
                ax.plot(ks, np.maximum(row, floor), color=color, lw=0.9, alpha=0.3)
            median = np.nanmedian(grid, axis=0)
            ax.plot(ks, median, color=color, lw=2.4, marker=marker, ms=7, mec=SURFACE,
                    mew=1.2, label=f'{label}: median of {len(runs)} runs')
            medians[fam] = median
        # Label each median at both ends: the higher one above, the lower one below.
        for i in (0, len(ks) - 1):
            ranked = sorted(medians.items(), key=lambda kv: kv[1][i], reverse=True)
            for rank, (fam, median) in enumerate(ranked):
                ax.annotate(f'{median[i]:+.2f}', (ks[i], median[i]),
                            xytext=(0, 9 if rank == 0 else -14), textcoords='offset points',
                            ha='center', fontsize=7.5, color=INK2)
        ax.axhline(0, color=AXIS, lw=1, zorder=0)
        ax.set_xticks(ks)
        ax.set_xticklabels([f'{k} flow{"s" * (k > 1)}' for k in ks])
        ax.set_xlim(ks[0] - 0.3, ks[-1] + 0.3)
        ax.set_xlabel('flows present in the forecast window')
        ax.set_title(name, loc='left', fontsize=9, color=INK)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylim(floor, 1.0)
    axes[0].set_ylabel('skill (mean over h = 1..H)')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=len(handles), fontsize=8)
    fig.suptitle(title + ' — by number of flows', x=0.01, ha='left', fontsize=10.5, color=INK)
    import textwrap
    windows = max(v['windows'] for r in flow_results for v in r['by_flows'].values())
    note = (f'Thin lines: individual runs (each run\'s per-flow-count values are on the next '
            f'page). Up to {windows} windows per flow count and run, from held-out episodes, '
            'with the same set of flows for 16 ticks before and 30 after the forecast origin; '
            'skill is computed within each flow count against its own naive baselines.'
            + (f' Clipped at -1: {", ".join(sorted(clipped))}.' if clipped else ''))
    fig.text(0.01, 0.015, '\n'.join(textwrap.wrap(note, 190)), fontsize=6.5, color=MUTED,
             linespacing=1.4)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.2)
    return fig


def _flows_runs_page(plt, flow_results, title):
    """One panel per run: joint and local skill by number of flows, with 95% CIs."""
    if not flow_results:
        return None
    ks = _flow_counts(flow_results)
    order = _flow_order(flow_results)
    n = len(order)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.35 * rows + 0.7),
                             sharex=True, sharey=True, squeeze=False)
    floor = -1.05
    for ax, r in zip(axes.flat, order):
        notes = []
        for key, color, name, dx in (('joint', JOINT, 'joint model', -0.08),
                                     ('local', LOCAL, 'local model', 0.0),
                                     ('reward', REWARD, 'reward (joint model)', 0.08)):
            pts = [(k, r['by_flows'][str(k)][key]) for k in ks
                   if str(k) in r['by_flows'] and (r['by_flows'][str(k)][key] or {})
                   .get('skill_mean') is not None]
            if not pts:
                continue
            xs = [k + dx for k, _ in pts]
            ys = [v['skill_mean'] for _, v in pts]
            for x, (_, v) in zip(xs, pts):
                lo, hi = v['skill_mean_ci95']
                if lo is not None and hi is not None and hi > floor:
                    ax.plot([x, x], [max(lo, floor), hi], color=color, lw=1.4, alpha=0.4,
                            solid_capstyle='round')
            ax.plot(xs, [max(y, floor) for y in ys], color=color, lw=1.6, marker='o',
                    ms=4, label=name)
            low = [f'{k}: {y:+.2f}' for (k, _), y in zip(pts, ys) if y < floor]
            if low:
                notes.append(f'{name.split()[0]} below axis at ' + ', '.join(low))
        if notes:       # the curves are low here, so the top of the panel is free
            ax.text(0.97, 0.96, '\n'.join(notes), transform=ax.transAxes, ha='right',
                    va='top', fontsize=6, color=INK2,
                    bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle='round,pad=0.25'))
        ax.axhline(0, color=AXIS, lw=1, zorder=0)
        ax.set_title(f'{r["run"].replace("ma_dreamer_", "")} ({_family(r)}, {r["state"]})',
                     fontsize=7, color=INK2, loc='left')
        ax.grid(axis='x', visible=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes[0, 0].set_ylim(floor, 1.0)
    axes[0, 0].set_xticks(ks)
    axes[0, 0].set_xlim(ks[0] - 0.4, ks[-1] + 0.4)
    for c in range(cols):
        last = max(rr for rr in range(rows) if rr * cols + c < n)
        axes[last, c].set_xlabel('flows present')
        axes[last, c].xaxis.set_tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel('skill')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=3, fontsize=8)
    fig.suptitle(title + ' — by number of flows, per run', x=0.01, ha='left',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def write_flows_pdf(flow_results: List[dict], path, title='World-model forecast skill'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    _style(plt)
    with PdfPages(path) as pdf:
        for fig in (_flows_summary_page(plt, flow_results, title),
                    _flows_runs_page(plt, flow_results, title)):
            pdf.savefig(fig)
            plt.close(fig)


def write_pdf(results: List[dict], path, title='World-model forecast skill',
              history: List[dict] = None, flow_results: List[dict] = None):
    """Report for ``results``; ``history`` (every scored checkpoint of the same
    runs) feeds the learner-update pages. Returns whether those pages exist."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    _style(plt)
    history = history or results
    with PdfPages(path) as pdf:
        head = latest(results)
        for fig in (_summary_page(plt, head, title),
                    _summary_page(plt, head, title, key='reward'),
                    _steps_page(plt, history, title),
                    _flows_summary_page(plt, flow_results or [], title),
                    _flows_runs_page(plt, flow_results or [], title),
                    _ranked_page(plt, head, title), _horizon_page(plt, head, title),
                    _training_page(plt, history)):
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
    return bool(curves(history))


def write_steps_pdf(history: List[dict], path, title='World-model forecast skill'):
    """Only the learner-update pages: one shared axis, then one panel per run."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if not curves(history):
        return False
    _style(plt)
    with PdfPages(path) as pdf:
        for fig in (_steps_page(plt, history, title), _training_page(plt, history)):
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
    return True
