#!/usr/bin/env python3
"""Aggregate 1-BDP comparisons and CDFs for ``benchmarks``."""

import csv
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', f'/tmp/matplotlib-{os.getuid()}')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.common import _load_config
from benchmarks.paper_style import _latex_escape
from benchmarks.plot_views import PlotRows, plot_views, save_plot_view, record_plot_view


PROTOCOL_COLORS = {
    'cubic': '#0C5DA5',
    'bbr3': '#FF9500',
    'astraea': '#00B945',
}
FALLBACK_COLORS = ['#845B97', '#FF2C01', '#686868', '#17becf', '#8c564b']
MARKERS = ['o', 's', '^', 'D', 'x', '+']
SUITE_TITLES = {
    'inter_rtt': 'Inter-RTT',
    'intra_rtt': 'Intra-RTT',
    'efficiency': 'Efficiency',
}


def _finite(value, default=math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _read_csv(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def _config_output(config_path: str) -> tuple:
    config_path = os.path.abspath(config_path)
    cfg = _load_config(config_path)
    output_root = Path(str(cfg.get('output_root', 'data')))
    if not output_root.is_absolute():
        output_root = Path(config_path).parent / output_root
    return cfg, output_root


def _approach_info(cfg: dict, rows: list) -> list:
    present = {str(row.get('approach') or '') for row in rows}
    ordered = []
    for raw in cfg.get('approaches') or []:
        key = str(raw.get('data_folder') or raw.get('name') or '')
        if key in present:
            ordered.append((key, str(raw.get('plot_label') or key), raw))
    known = {key for key, _, _ in ordered}
    for key in sorted(present - known):
        label = next(
            (str(row.get('plot_label') or key) for row in rows
             if row.get('approach') == key),
            key,
        )
        ordered.append((key, label, {}))
    return ordered


def _style(raw: dict, index: int) -> tuple:
    protocol = str(raw.get('protocol') or '').lower()
    color = str(raw.get('color') or PROTOCOL_COLORS.get(
        protocol, FALLBACK_COLORS[index % len(FALLBACK_COLORS)]))
    marker = str(raw.get('marker') or MARKERS[index % len(MARKERS)])
    return color, marker


def _plot_label(label: str) -> str:
    """Escape display labels when a preceding paper plot has enabled LaTeX."""
    return _latex_escape(label) if plt.rcParams['text.usetex'] else label


def _mean_std(values: list) -> tuple:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if not finite.size:
        return math.nan, math.nan
    return (
        float(np.mean(finite)),
        float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
    )


def _responsiveness_summary(cfg: dict, output_root: Path) -> list:
    bench = cfg.get('benchmark') or {}
    queues = [float(value) for value in bench.get('bdp_multipliers') or []]
    output = []
    for queue in queues:
        tag = f'{queue:g}'.replace('.', 'p')
        rows = [
            row for row in _read_csv(output_root / f'qmult{tag}' / 'metrics.csv')
            if not str(row.get('error') or '').strip()
        ]
        for approach, label, _ in _approach_info(cfg, rows):
            subset = [row for row in rows if row.get('approach') == approach]
            throughput = []
            mean_rtt = []
            p95_rtt = []
            loss = []
            for row in subset:
                scheduled_bw = _finite(row.get('mean_scheduled_bw_mbps'))
                scheduled_rtt = _finite(row.get('mean_scheduled_rtt_ms'))
                if scheduled_bw > 0:
                    throughput.append(
                        _finite(row.get('mean_thr_mbps')) / scheduled_bw)
                if scheduled_rtt > 0:
                    measured_mean = _finite(row.get('mean_rtt_ms'))
                    if not math.isfinite(measured_mean):
                        measured_mean = _finite(row.get('mean_srtt_ms'))
                    measured_p95 = _finite(row.get('p95_rtt_ms'))
                    if not math.isfinite(measured_p95):
                        measured_p95 = _finite(row.get('p95_srtt_ms'))
                    mean_rtt.append(measured_mean / scheduled_rtt)
                    p95_rtt.append(measured_p95 / scheduled_rtt)
                loss.append(_finite(row.get('mean_loss_ratio')))
            throughput_mean, throughput_std = _mean_std(throughput)
            mean_rtt_mean, mean_rtt_std = _mean_std(mean_rtt)
            p95_rtt_mean, p95_rtt_std = _mean_std(p95_rtt)
            loss_mean, loss_std = _mean_std(loss)
            output.append({
                'approach': approach,
                'plot_label': label,
                'bdp_multiplier': queue,
                'completed_runs': len(subset),
                'throughput_utilization_mean': throughput_mean,
                'throughput_utilization_std': throughput_std,
                'mean_rtt_inflation_mean': mean_rtt_mean,
                'mean_rtt_inflation_std': mean_rtt_std,
                'p95_rtt_inflation_mean': p95_rtt_mean,
                'p95_rtt_inflation_std': p95_rtt_std,
                'mean_loss_ratio': loss_mean,
                'mean_loss_ratio_std': loss_std,
            })
    return output


def _write_responsiveness_summary(path: Path, rows: list) -> None:
    fields = [
        'approach', 'plot_label', 'bdp_multiplier', 'completed_runs',
        'throughput_utilization_mean', 'throughput_utilization_std',
        'mean_rtt_inflation_mean', 'mean_rtt_inflation_std',
        'p95_rtt_inflation_mean', 'p95_rtt_inflation_std',
        'mean_loss_ratio', 'mean_loss_ratio_std',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in rows)
    os.replace(temporary, path)


def _responsiveness_lines(cfg: dict, figure_dir: Path, rows: list,
                          approaches: list, queues: list) -> bool:
    """Per-queue error-bar summary. Not drawn by the default aggregate
    pipeline (only the CDFs are); kept for plot_ablations / plot_champion."""
    metrics = [
        ('throughput_utilization_mean', 'throughput_utilization_std',
         'Mean goodput / scheduled BW', True),
        ('mean_rtt_inflation_mean', 'mean_rtt_inflation_std',
         'Mean RTT / scheduled RTT', False),
        ('p95_rtt_inflation_mean', 'p95_rtt_inflation_std',
         'P95 RTT / scheduled RTT', False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharex=True)
    drew = False
    for index, (approach, label, raw) in enumerate(approaches):
        color, _ = _style(raw, index)
        subset = {
            float(row['bdp_multiplier']): row for row in rows
            if row['approach'] == approach
        }
        for ax, (key, std_key, ylabel, higher_better) in zip(axes, metrics):
            y = [_finite(subset.get(queue, {}).get(key)) for queue in queues]
            if not any(math.isfinite(value) for value in y):
                continue
            error = [
                _finite(subset.get(queue, {}).get(std_key), 0.0)
                for queue in queues
            ]
            ax.errorbar(queues, y, yerr=error, color=color, label=_plot_label(label),
                        marker='o', markersize=4, capsize=3, linestyle='none')
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Queue (BDP multiplier)')
            ax.set_xticks(queues)
            ax.grid(True, alpha=0.25)
            ax.set_title('Higher is better' if higher_better else 'Lower is better',
                         fontsize=8)
            drew = True
    if not drew:
        plt.close(fig)
        return False
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(
            handles, labels, loc='best', ncol=1,
            frameon=True, framealpha=0.72, fontsize=5.5, columnspacing=0.8,
            handlelength=1.8)
    fig.suptitle('Responsiveness at 1 BDP', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figure_dir.mkdir(parents=True, exist_ok=True)
    target = figure_dir / 'responsiveness_by_queue'
    save_plot_view(fig, target, rows)
    print(f'[benchmarks] wrote {target}.pdf', flush=True)
    return True


def _responsiveness_cdf_summaries(cfg: dict, output_root: Path,
                                  queues: list) -> bool:
    """Regenerate each queue's CDF summary with configured approach colors."""
    from benchmarks.responsiveness import runner as base

    configured_colors = base._configured_approach_colors(cfg)
    specific_keys = base._specific_plot_keys(cfg)
    made = False
    for queue in queues:
        tag = f'{queue:g}'.replace('.', 'p')
        queue_root = output_root / f'qmult{tag}'
        metrics_path = queue_root / 'metrics.csv'
        if not metrics_path.is_file():
            continue
        # Earlier paper plotters enable LaTeX globally in ``plot_all``. Keep
        # the standalone responsiveness labels independent of that state.
        with plt.rc_context({'text.usetex': False}):
            base._plot_summary(
                str(metrics_path),
                str(queue_root / 'responsiveness_summary.pdf'),
                specific_keys=specific_keys,
                configured_colors=configured_colors,
            )
        made = True
    return made


def plot_responsiveness_cdfs(config_path: str) -> int:
    """Classic goodput/SRTT/RTT CDF panels."""
    cfg, output_root = _config_output(config_path)
    rows = _responsiveness_summary(cfg, output_root)
    queues = (cfg.get('benchmark') or {}).get('bdp_multipliers', [1])
    made = False
    for figure_dir, view_rows in plot_views(cfg, rows, output_root / 'figures'):
        made |= _responsiveness_view_cdfs(cfg, output_root, figure_dir, view_rows, queues)
    return 0 if made else 1


def plot_responsiveness_aggregates(config_path: str) -> int:
    """Summarize the retained 1-BDP responsiveness results."""
    cfg, output_root = _config_output(config_path)
    rows = _responsiveness_summary(cfg, output_root)
    if not rows:
        print(f'[benchmarks] no responsiveness metrics below {output_root}')
        return 1
    summary_path = output_root / 'responsiveness_queue_summary.csv'
    _write_responsiveness_summary(summary_path, rows)
    print(f'[benchmarks] wrote {summary_path}', flush=True)
    queues = [
        float(value)
        for value in (cfg.get('benchmark') or {}).get('bdp_multipliers') or []
    ]
    cdf_summaries = _responsiveness_cdf_summaries(
        cfg, output_root, queues)
    made = cdf_summaries
    for figure_dir, view_rows in plot_views(cfg, rows, output_root / 'figures'):
        cdfs = _responsiveness_view_cdfs(cfg, output_root, figure_dir, view_rows, queues)
        made = made and cdfs
    return 0 if made else 1


def _responsiveness_view_cdfs(cfg, output_root, figure_dir, view_rows, queues,
                              avg_rtt_panel=True):
    """Keep each model's CDFs beside its other aggregate figures."""
    from matplotlib.backends.backend_pdf import PdfPages
    from benchmarks.responsiveness import runner

    baselines = ('cubic', 'astraea', 'bbr3')
    selected = {row['approach'] for row in view_rows} | set(baselines)
    colors = runner._configured_approach_colors(cfg)
    made = False
    figure_dir.mkdir(parents=True, exist_ok=True)
    for queue in queues:
        tag = f'{queue:g}'.replace('.', 'p')
        queue_root = output_root / f'qmult{tag}'
        trials = [row for row in runner._read_metrics(str(queue_root / 'metrics.csv'))
                  if row.get('approach') in selected and not row.get('error')]
        if not trials:
            continue
        trials = PlotRows(runner._enrich_kernel_rtt_rows(trials), baselines=baselines)
        target = figure_dir / f'responsiveness_cdf_qmult{tag}.pdf'
        with plt.rc_context({'text.usetex': False}), PdfPages(target) as pdf:
            reference_details = runner._plot_summary_page(
                pdf, trials, f'Responsiveness — {queue:g}x BDP', color_map=colors,
                output_root=str(queue_root), note=trials.note,
                avg_rtt_panel=avg_rtt_panel)
        record_plot_view(target, trials, reference_details=reference_details)
        print(f'[benchmarks] wrote {target}', flush=True)
        made = True
    return made
