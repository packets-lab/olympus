"""Individual Astraea reward metrics and signed contributions for PDF pages."""

import matplotlib.pyplot as plt
import numpy as np

from olympus.rewards.astraea import DEFAULT_WEIGHTS

COEFFICIENTS = tuple(DEFAULT_WEIGHTS[name + '_weight'] for name in
                     ('throughput', 'latency', 'loss', 'fairness', 'stability'))


RAW_TERMS = ('r_thr', 'r_lat', 'r_loss', 'r_fair', 'r_stab')
_NAMES = ('Throughput', 'Latency', 'Loss', 'Fairness', 'Stability')
_COLORS = ('#4878cf', '#e15759', '#b279a2', '#f28e2c', '#59a14f')


def _shared_series(values):
    """Take one copy of a shared team value, retaining missing ticks as gaps."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values
    first = np.argmax(np.isfinite(values), axis=-1)
    return np.take_along_axis(values, first[:, None], axis=-1)[:, 0]


def component_figure(x, data, title, xlabel, window=1):
    """Show all five terms, including zero terms, plus clipping separately.

    The same layout works for full episode traces and episode-mean training
    summaries. Each metric has its own vertical scale; weighted penalties
    carry a negative sign so their sum is the unclipped reward.
    """
    if not all(key in data for key in RAW_TERMS + ('unclipped', 'final_reward', 'clip_adjustment')):
        return None
    x = np.asarray(x, dtype=float)
    fig, axes = plt.subplots(6, 2, figsize=(14, 17), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    window = min(max(int(window), 1), max(len(x), 1))

    def draw(ax, values, label, color):
        values = _shared_series(values)
        if window > 1:
            ax.plot(x, values, color=color, alpha=.25, linewidth=.6)
            finite = np.isfinite(values)
            kernel = np.ones(window)
            total = np.convolve(np.where(finite, values, 0.), kernel, mode='full')[:len(values)]
            count = np.convolve(finite.astype(float), kernel, mode='full')[:len(values)]
            smoothed = np.where(finite, total / np.maximum(count, 1), np.nan)
            ax.plot(x, smoothed, label=label, color=color, linewidth=1.2)
        else:
            ax.plot(x, values, label=label, color=color, linewidth=.9)

    for index, (key, name, weight, color) in enumerate(zip(RAW_TERMS, _NAMES, COEFFICIENTS, _COLORS)):
        signed_weight = weight if index == 0 else -weight
        raw = _shared_series(data[key])
        draw(axes[index, 0], raw, key.replace('r_', 'R_'), color)
        axes[index, 0].set_title(f'{name}: raw {key.replace("r_", "R_")}', loc='left', fontsize=10)
        axes[index, 0].set_ylabel('Metric value')
        weighted_label = f'{signed_weight:+g} × {key.replace("r_", "R_")}'
        draw(axes[index, 1], signed_weight * raw, weighted_label, color)
        axes[index, 1].set_title(f'{name} contribution: {weighted_label}', loc='left', fontsize=10)
        axes[index, 1].set_ylabel('Signed reward contribution')

    draw(axes[5, 0], data['unclipped'], 'Unclipped sum of all five terms', '#777777')
    draw(axes[5, 0], data['final_reward'], 'Final reward clipped to ±0.1', '#111111')
    axes[5, 0].set_title('Astraea Eq. 8: unclipped and final reward', loc='left', fontsize=10)
    axes[5, 0].set_ylabel('Shared reward')
    draw(axes[5, 1], data['clip_adjustment'], 'Final reward − unclipped reward', '#9c755f')
    axes[5, 1].set_title('Clipping adjustment', loc='left', fontsize=10)
    axes[5, 1].set_ylabel('Reward adjustment')
    for ax in axes.flat:
        ax.axhline(0., color='#555555', linewidth=.5, alpha=.6)
        ax.grid(True, alpha=.25)
        ax.legend(loc='best', fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.text(.07, .012,
             'One shared team value per complete joint tick; missing measurements remain gaps. '
             'All five components are shown even when zero.\n'
             'Final reward = sum of the five signed contributions + clipping adjustment.'
             + (f' Pale: recorded values; bold: trailing {window}-sample mean.' if window > 1 else ''),
             fontsize=9, color='#555555')
    fig.tight_layout(rect=[0, .045, 1, .965])
    return fig
