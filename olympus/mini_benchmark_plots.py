"""PDF aggregates for periodic inter-/intra-RTT benchmarks."""

import csv
from math import ceil
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


def metric_series(rows, approach, metric):
    """Equal-weight trial means and sample SD across repeats at each RTT."""
    subset = [r for r in rows if r.get('approach') == approach and not r.get('error')]
    points = []
    for rtt in sorted({float(r['rtt_ms']) for r in subset}):
        values = []
        for row in subset:
            if float(row['rtt_ms']) != rtt:
                continue
            try:
                value = float(row.get(metric, ''))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
        if values:
            points.append((rtt, np.mean(values), np.std(values, ddof=1) if len(values) > 1 else 0))
    return np.asarray(points).reshape(-1, 3)


def plot_intra_checkpoints(root, rows):
    """Plot mean intra-RTT fairness against base RTT for each evaluated checkpoint."""
    from benchmarks import paper_style as style
    import matplotlib.pyplot as plt

    trials = {}
    units = set()
    for row in rows:
        if row['suite'] != 'intra_rtt' or row['kind'] != 'model' or row.get('error'):
            continue
        approach = row['approach']
        match = re.fullmatch(r'.+_(ep|step)([0-9]+)', approach)
        if match:
            units.add(match[1])
            trials.setdefault((int(match[2]), approach), []).append(row)

    checkpoints = []
    for (episode, approach), group in sorted(trials.items()):
        points = metric_series(group, approach, 'goodput_ratio_total_mean')
        if len(points):
            checkpoints.append((episode, dict(points[:, :2])))
    if not checkpoints:
        return None

    rtts = sorted({rtt for _, means in checkpoints for rtt in means})
    output = Path(root) / 'all_checkpoints_intra_rtt_qmult1.pdf'
    with plt.style.context('default'):
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        colors = plt.get_cmap('tab10').colors
        linestyles = ('-', '--', '-.', ':')
        for index, (episode, means) in enumerate(checkpoints):
            style_index, color_index = divmod(index, len(colors))
            ax.plot(rtts, [means.get(rtt, np.nan) for rtt in rtts],
                    color=colors[color_index], linestyle=linestyles[style_index % len(linestyles)],
                    marker='o', markersize=3, linewidth=1.25, label=f'{episode:,}')
        ax.set(title='Intra-RTT fairness by checkpoint', xlabel='Base RTT of both flows (ms)',
               ylabel='Mean fairness (min / max goodput)', xticks=rtts, ylim=(0, 1.02))
        ax.grid(color='0.90')
        ax.set_axisbelow(True)
        ax.legend(title='Training step' if units == {'step'} else 'Training episode', ncol=ceil(len(checkpoints) / 22), frameon=False,
                  loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
        with TemporaryDirectory(dir=output.parent) as temporary:
            style.save(fig, Path(temporary) / output.stem)
            (Path(temporary) / output.name).replace(output)
    return output


def plot_fairness(config_path):
    from benchmarks.common import _load_config
    from benchmarks import paper_style as style
    from benchmarks.plot_views import plot_views, save_plot_view
    import matplotlib.pyplot as plt

    cfg = _load_config(config_path)
    root = Path(cfg['output_root'])
    with (root / 'metrics.csv').open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if not r.get('error')]
    if not rows:
        return 1
    suite = rows[0]['suite']
    metrics = [
        ('delay_ratio_mean', 'delay_ratio', 'Mean SRTT / per-flow base RTT'),
        ('mean_total_goodput_mbps', 'average_goodput', 'Mean total goodput (Mbps)'),
        ('goodput_ratio_total_mean', 'min_max_fairness', 'Min / max goodput'),
    ]
    style.use_science()
    made = 0
    for directory, view in plot_views(cfg, rows, root / 'figures'):
        for key, filename, ylabel in metrics:
            fig, ax = plt.subplots(figsize=(6.0, 3.4))
            for index, approach in enumerate(cfg['approaches']):
                label = approach.get('data_folder') or approach['name']
                points = metric_series(view, label, key)
                if not len(points):
                    continue
                color, marker, title = style.style_for(approach, index)
                ax.errorbar(points[:, 0], points[:, 1], yerr=points[:, 2],
                            color=color, marker=marker, label=title, capsize=3)
            ax.set(xlabel=('Flow 2 base RTT (ms); flow 1 = 10 ms'
                           if suite == 'inter_rtt' else 'Base RTT of both flows (ms)'),
                   ylabel=ylabel, xticks=cfg['benchmark']['rtt_ms_values'])
            if key == 'goodput_ratio_total_mean':
                ax.set_ylim(0, 1.05)
            ax.legend(fontsize=6)
            ax.set_title('Mean ± SD across three trials', fontsize=9)
            save_plot_view(fig, directory / f'{filename}_{suite}_qmult1', view)
            made += 1
    if suite == 'intra_rtt':
        plot_intra_checkpoints(root, rows)
    return 0 if made else 1
