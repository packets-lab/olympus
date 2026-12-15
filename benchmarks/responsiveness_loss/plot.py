#!/usr/bin/env python3
"""Overlay responsiveness CDFs measured with and without random loss.

Each approach measured in both suites gets one colour: solid lines are the
loss-free traces, dashed lines the same traces with random loss. The panels
are the per-run average goodput CDF and average SRTT CDF, computed as in the
loss-free responsiveness figure. Both suites replay identical bandwidth/RTT
traces, which is checked per run, so one grey scheduled-bandwidth and
base-RTT reference serves both.

    ./venv_training/bin/python -m benchmarks.responsiveness_loss.plot
"""

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.aggregate_plots import _config_output
from benchmarks.plot_views import plot_views
from benchmarks.responsiveness import runner
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BASELINES = ('cubic', 'astraea', 'bbr3')
REFERENCE_COLOR = '#686868'
FALLBACK_COLORS = ['#845B97', '#FF2C01', '#17becf', '#8c564b', '#0C5DA5']


def _tag(queue: float) -> str:
    return f'{float(queue):g}'.replace('.', 'p')


def _trials(queue_root: Path) -> list:
    rows = [row for row in runner._read_metrics(str(queue_root / 'metrics.csv'))
            if not str(row.get('error') or '').strip()]
    return runner._enrich_kernel_rtt_rows(rows)


def _check_same_traces(lossy: list, loss_free: list) -> None:
    """Fail when a run number's trace differs between the two suites."""
    def traces(rows):
        return {(row['approach'], int(float(row['run']))): row for row in rows}

    reference = traces(loss_free)
    bad = []
    for key, row in traces(lossy).items():
        other = reference.get(key)
        if other is None:
            continue
        for field in ('seed', 'mean_scheduled_bw_mbps', 'mean_scheduled_rtt_ms'):
            a = runner._finite_float(row.get(field))
            b = runner._finite_float(other.get(field))
            if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
                bad.append(f'{key[0]} run {key[1]} {field}: {a:g} vs {b:g}')
    if bad:
        raise ValueError('lossy and loss-free traces differ; keep the two '
                         'configs in step:\n  ' + '\n  '.join(bad[:10]))


def _label(rows: list, approach: str) -> str:
    return next((row.get('plot_label') for row in rows
                 if row.get('approach') == approach and row.get('plot_label')),
                approach)


def _figure(target: Path, approaches: list, sets: dict, colors: dict,
            loss_label: str, title: str) -> None:
    fig, (goodput_ax, srtt_ax) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    handles = []
    for index, approach in enumerate(approaches):
        color = colors.get(approach) or FALLBACK_COLORS[index % len(FALLBACK_COLORS)]
        for name, linestyle in (('loss_free', '-'), ('lossy', '--')):
            rows, queue_root = sets[name]
            subset = [row for row in rows if row['approach'] == approach]
            runner._plot_cdf(goodput_ax, runner._float_values(subset, 'mean_thr_mbps'),
                             '_nolegend_', color=color, linestyle=linestyle)
            runner._plot_histogram_cdf(
                srtt_ax, runner._rtt_values_for_plot(subset, str(queue_root)),
                '_nolegend_', color=color, linestyle=linestyle)
        handles.append(Line2D([], [], color=color, linewidth=1.4,
                              label=_label(sets['loss_free'][0], approach)))
    # Identical traces in both suites, so the loss-free rows give the
    # reference for both.
    refs = runner._schedule_reference_rows(
        [row for row in sets['loss_free'][0] if row['approach'] in approaches])
    reference = dict(color=REFERENCE_COLOR, linewidth=1.7, linestyle=':', zorder=10)
    runner._plot_cdf(goodput_ax, runner._float_values(refs, 'mean_scheduled_bw_mbps'),
                     '_nolegend_', **reference)
    runner._plot_histogram_cdf(srtt_ax, runner._float_values(refs, 'mean_scheduled_rtt_ms'),
                               '_nolegend_', **reference)
    keys = [
        Line2D([], [], color='black', linewidth=1.4, linestyle='-', label='No loss'),
        Line2D([], [], color='black', linewidth=1.4, linestyle='--', label=loss_label),
        Line2D([], [], label='Scheduled BW / base RTT', **reference),
    ]
    # Approaches on the first legend row, line-style keys on the second; the
    # legend fills column by column, so interleave the two padded rows.
    ncol = max(len(handles), len(keys))
    blank = Line2D([], [], linestyle='none', label=' ')
    top = handles + [blank] * (ncol - len(handles))
    bottom = keys + [blank] * (ncol - len(keys))
    handles = [item for pair in zip(top, bottom) for item in pair]
    goodput_ax.set(xlabel='Average Goodput (Mbps)', ylabel='% of Runs',
                   title='Goodput CDF')
    srtt_ax.set(xlabel='Average SRTT (ms)', ylabel='% of Runs', title='SRTT CDF')
    for ax in (goodput_ax, srtt_ax):
        ax.grid(True, alpha=0.25)
    fig.suptitle(title, fontsize=12, fontweight='bold')
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.26,
                        wspace=0.22)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.01),
               ncol=ncol, frameon=False, fontsize=8.4)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[resp_loss_plot] wrote {target}', flush=True)


def plot_from_config(config_path: str) -> int:
    config_path = str(Path(config_path).resolve())
    cfg, output_root = _config_output(config_path)
    reference = cfg.get('loss_free_config')
    if not reference:
        print(f'[resp_loss_plot] {config_path} sets no loss_free_config')
        return 1
    reference = Path(config_path).parent / reference
    _, loss_free_root = _config_output(str(reference))
    bench = cfg.get('benchmark') or {}
    low, high = (float(value) for value in bench['loss_pct_range'])
    loss_label = f'{low:g}–{high:g}% random loss'
    colors = runner._configured_approach_colors(cfg)
    made = 0
    for queue in bench.get('bdp_multipliers') or [1]:
        tag = _tag(queue)
        sets = {
            'lossy': (_trials(output_root / f'qmult{tag}'), output_root / f'qmult{tag}'),
            'loss_free': (_trials(loss_free_root / f'qmult{tag}'),
                          loss_free_root / f'qmult{tag}'),
        }
        _check_same_traces(sets['lossy'][0], sets['loss_free'][0])
        both = ({row['approach'] for row in sets['lossy'][0]}
                & {row['approach'] for row in sets['loss_free'][0]})
        if not both:
            print(f'[resp_loss_plot] no approach has both lossy and loss-free '
                  f'runs at {queue:g}x BDP')
            continue
        order = [str(raw.get('data_folder') or raw.get('name') or '')
                 for raw in cfg.get('approaches') or []]
        rank = {key: index for index, key in enumerate(order)}
        view_rows = [{'approach': key} for key in sorted(both)]
        name = f'responsiveness_cdf_loss_vs_noloss_qmult{tag}.pdf'
        with plt.rc_context({'text.usetex': False}):
            for directory, rows in plot_views(cfg, view_rows, output_root / 'figures'):
                shown = ({row['approach'] for row in rows} | set(BASELINES)) & both
                approaches = sorted(shown, key=lambda key: (rank.get(key, len(rank)), key))
                _figure(directory / name, approaches, sets, colors, loss_label,
                        f'Responsiveness with and without loss — {queue:g}x BDP')
                made += 1
    return 0 if made else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default=str((Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/responsiveness_loss' / 'config_stochastic.yaml')))
    args = parser.parse_args(argv)
    return plot_from_config(args.config)


if __name__ == '__main__':
    raise SystemExit(main())
