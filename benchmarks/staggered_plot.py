#!/usr/bin/env python3
"""Plot the fairness of N staggered flows against RTT.

Shared by the three-, four- and five-flow intra suites, where every flow has
the cell RTT, and the five-flow inter suites, where the cell RTT is the
shortest flow's and the others sit ``flow_rtt_offsets_ms`` above it. Each
suite's plot.py names its suite. Four figures per BDP multiplier, all scored
on the final score window, when every flow shares the link:

- ``one_minus_r_fair_<suite>_<q>``: 1 - R_fair. Each point is the mean of the
  runs' per-second means, and the band is one standard deviation between
  runs.
- ``goodput_ratio_<suite>_<q>``: the per-second min/max goodput ratio over
  the flows, pooled over a cell's runs, drawn as the intra-RTT figure draws
  it.
- ``norm_goodput_<suite>_<q>``: the aggregate goodput of all flows as a
  fraction of the link. Each point is the mean of the runs' means; the band is
  one standard deviation between runs. A dotted line marks the
  under-utilisation threshold.
- ``delay_ratio_<suite>_<q>``: every flow's SRTT samples divided by its own
  base RTT, pooled over all flows in a run; each point is the mean of the
  runs' means, and the band is one standard deviation between runs. Dotted
  lines mark an empty queue (1) and a full queue: 1 + BDP multiplier, or in an
  inter suite, whose queue is sized from its longest flow RTT, the mean over
  the flows of 1 + queue delay / own base RTT.

Red dots mark cells whose aggregate goodput is below the configured fraction
of the link, as in the intra-RTT figure.

A suite whose config names ``compare_config`` and ``compare_suite`` (the
inverse inter suite names the forward one) also writes
``<metric>_join_order_<q>``: the named suite in solid lines, this suite in
dashed lines.
"""

import argparse
import math
from pathlib import Path
import sys

from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.plot_views import plot_views, save_plot_view
from benchmarks.rtt_utilization import (
    mark_underutilization, utilization_options,
)
from benchmarks import paper_style as style
from benchmarks.common import (
    RTT_OFFSET_SUITES, STAGGERED_SUITES, _bench_cfg, _load_config, _read_rows,
    _summaries, _summary_fields, _write_rows,
)
from benchmarks.intra.plot import _approach_cfg, _approach_order, _legend
import matplotlib.pyplot as plt
import numpy as np


# (file stem before _<suite>_<q>, mean column, std column, y label, y limits
# or None for automatic, reference lines: 'r_fair', 'utilisation', 'queue'
# or None)
FIGURES = (
    ('one_minus_r_fair', 'one_minus_r_fair_mean',
     'one_minus_r_fair_std', r'$1 - R_{\mathrm{fair}}$', None, 'r_fair'),
    ('goodput_ratio', 'goodput_ratio_total_mean',
     'goodput_ratio_total_std', 'Goodput Ratio (min/max)', (-0.1, 1.1), None),
    ('norm_goodput', 'norm_goodput_mean', 'norm_goodput_std',
     'Normalised aggregate goodput', None, 'utilisation'),
    ('delay_ratio', 'delay_ratio_mean', 'delay_ratio_std',
     'Mean SRTT / base RTT (all flows)', None, 'queue'),
)
REFERENCE_COLOR = '#686868'


def _text(text: str) -> str:
    return style._latex_escape(text) if plt.rcParams['text.usetex'] else text


def _reference_line(ax, y: float, text: str) -> None:
    ax.axhline(y, color=REFERENCE_COLOR, linewidth=0.6, linestyle=':',
               label='_nolegend_')
    ax.text(0.01, y, f' {_text(text)}', transform=ax.get_yaxis_transform(),
            fontsize=5.5, color=REFERENCE_COLOR, va='bottom', ha='left')


def _full_queue_curve(ax, block: dict, rtts: list, qmult: float) -> None:
    """Pooled delay ratio of a full queue against the shortest flow RTT.

    The queue holds ``qmult`` BDPs of the longest flow RTT, so a flow at
    ``rtt + offset`` sees 1 + qmult * (rtt + max offset) / (rtt + offset).
    """
    offsets = np.asarray(block['flow_rtt_offsets_ms'], dtype=float)
    xs = np.linspace(min(rtts), max(rtts), 200)
    ys = [float(np.mean(1.0 + qmult * (x + offsets.max()) / (x + offsets)))
          for x in xs]
    ax.plot(xs, ys, color=REFERENCE_COLOR, linewidth=0.6, linestyle=':',
            label='_nolegend_')
    # Above the curve's right end: the curve rises to the left of it.
    ax.annotate(f'full {qmult:g} BDP queue', (xs[-1], ys[-1]),
                xytext=(-2, 4), textcoords='offset points', fontsize=5.5,
                color=REFERENCE_COLOR, va='bottom', ha='right')


def _series(rows: list, suite: str, approach: str, qmult: float,
            mean_key: str, std_key: str) -> tuple:
    subset = sorted(
        (row for row in rows
         if row.get('suite') == suite
         and row.get('approach') == approach
         and style.finite(row.get('bdp_multiplier')) == float(qmult)
         and math.isfinite(style.finite(row.get(mean_key)))),
        key=lambda row: style.finite(row.get('rtt_ms')))
    x = [style.finite(row.get('rtt_ms')) for row in subset]
    y = [style.finite(row.get(mean_key)) for row in subset]
    e = [style.finite(row.get(std_key), 0.0) for row in subset]
    return x, y, e


def _order_label(block: dict) -> str:
    offsets = [float(value) for value in block['flow_rtt_offsets_ms']]
    if offsets == sorted(offsets):
        return 'Shortest RTT joins first'
    if offsets == sorted(offsets, reverse=True):
        return 'Longest RTT joins first'
    return 'Join order ' + ', '.join(f'+{value:g}' for value in offsets) + ' ms'


def _xlabel(block: dict) -> str:
    offsets = sorted(float(value) for value in block.get('flow_rtt_offsets_ms') or [])
    if not offsets:
        return 'RTT (ms)'
    others = ', '.join(f'+{value:g}' for value in offsets[1:])
    return f'Shortest flow RTT (ms); the other flows {others} ms'


def _figure(sets: list, cfg: dict, qmult: float, block: dict,
            figure_stem: Path, mean_key: str, std_key: str, ylabel: str,
            ylim, reference) -> bool:
    """Draw one metric; ``sets`` lists (rows, suite, block), solid first.

    A second set is drawn dashed, and both join orders get a legend key.
    """
    approaches = _approach_order(cfg, sets[-1][0])
    approach_cfg = _approach_cfg(cfg)
    utilization = utilization_options(cfg)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    drew = False
    for set_index, (rows, suite, _) in enumerate(sets):
        for index, approach in enumerate(approaches):
            x, y, e = _series(rows, suite, approach, qmult, mean_key, std_key)
            if not x:
                continue
            color, _, label = style.style_for(
                approach_cfg.get(approach, {'plot_label': approach}), index)
            if set_index == 0:
                style.plot_line_with_band(ax, x, y, e, color, label)
            else:
                ax.plot(x, y, color=color, linewidth=0.9, linestyle='--',
                        label='_nolegend_')
                ax.fill_between(x, [a - b for a, b in zip(y, e)],
                                [a + b for a, b in zip(y, e)], color=color,
                                alpha=0.10, linewidth=0, label='_nolegend_')
            mark_underutilization(ax, rows, suite, approach, qmult,
                                  utilization, mean_key=mean_key)
            drew = True
    if not drew:
        plt.close(fig)
        return False
    if len(sets) > 1:
        for set_index, (_, _, set_block) in enumerate(sets):
            ax.plot([], [], color='black', linewidth=0.9,
                    linestyle='--' if set_index else '-',
                    label=_order_label(set_block))
    flows = int(block['flows'])
    if reference == 'r_fair':
        # The least fair split, one flow holding the whole link.
        floor = 1.0 - math.sqrt(flows - 1) / flows
        _reference_line(ax, floor, 'one flow takes all')
        ylim = (floor - 0.03, 1.02)
    elif reference == 'utilisation':
        # The fraction below which a cell gets a red under-utilisation dot.
        threshold = utilization['threshold'] / utilization['capacity']
        _reference_line(ax, threshold, f'{threshold:.0%} of the link')
        ylim = (min(threshold - 0.05, ax.dataLim.y0 - 0.02), 1.0)
    elif reference == 'queue':
        _reference_line(ax, 1.0, 'empty queue')
        if block.get('flow_rtt_offsets_ms'):
            rtts = [style.finite(row.get('rtt_ms'))
                    for rows, _, _ in sets for row in rows]
            _full_queue_curve(ax, block, [r for r in rtts if math.isfinite(r)],
                              qmult)
        else:
            _reference_line(ax, 1.0 + qmult, f'full {qmult:g} BDP queue')
        # dataLim covers the curves, their bands and the reference lines.
        ylim = (min(0.9, ax.dataLim.y0), ax.dataLim.y1 + 0.15)
    ax.set(xlabel=_xlabel(block), ylabel=ylabel, ylim=ylim)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
    if not (cfg.get('legend_layout') and style.top_legend(
            fig, ax, cfg['legend_layout'], approach_cfg)):
        _legend(fig, ax, ncol=len(approaches), inside=True)
    save_plot_view(fig, figure_stem, sets[-1][0])
    print(f'[{sets[-1][1]}_plot] wrote {figure_stem}.pdf')
    return True


def _suite_rows(config_path: Path, suite: str) -> tuple:
    """A suite's config, bench, output folder and summary rows.

    The summary is rebuilt from the per-trial metrics, the source of truth.
    """
    cfg = _load_config(str(config_path))
    output = Path(cfg.get('output_root', 'data'))
    if not output.is_absolute():
        output = config_path.parent / output
    bench = _bench_cfg(cfg)
    metric_rows = _read_rows(str(output / 'metrics.csv'))
    if metric_rows:
        _write_rows(str(output / 'summary.csv'),
                    _summary_fields(suite),
                    _summaries(metric_rows, bench))
    rows = [row for row in _read_rows(str(output / 'summary.csv'))
            if row.get('suite') == suite]
    return cfg, bench, output, rows


def plot_from_config(config_path: str, suite: str) -> int:
    if suite not in STAGGERED_SUITES:
        raise ValueError(f'{suite!r} is not a staggered suite: '
                         f'{sorted(STAGGERED_SUITES)}')
    path = Path(config_path).resolve()
    cfg, bench, output, rows = _suite_rows(path, suite)
    if not rows:
        print(f'[{suite}_plot] no summary data at {output / "summary.csv"}')
        return 1
    compare = None
    if cfg.get('compare_config'):
        other_suite = str(cfg.get('compare_suite') or '')
        if other_suite not in RTT_OFFSET_SUITES:
            raise ValueError(f'compare_suite {other_suite!r} is not one of '
                             f'{sorted(RTT_OFFSET_SUITES)}')
        _, other_bench, other_output, other_rows = _suite_rows(
            (path.parent / str(cfg['compare_config'])).resolve(), other_suite)
        if other_rows:
            compare = (other_rows, other_suite, other_bench[other_suite])
        else:
            print(f'[{suite}_plot] no {other_suite} results under '
                  f'{other_output}; skipping the join-order comparison')
    style.use_science()
    block = bench[suite]
    made = 0
    for directory, subset in plot_views(cfg, rows, output / 'figures'):
        own = (subset, suite, block)
        for qmult in block['bdp_multipliers']:
            tag = f'{float(qmult):g}'
            for stem, mean_key, std_key, ylabel, ylim, reference in FIGURES:
                made += _figure(
                    [own], cfg, float(qmult), block,
                    directory / f'{stem}_{suite}_{tag}', mean_key, std_key,
                    ylabel, ylim, reference)
                if compare is None:
                    continue
                shown = {row.get('approach') for row in subset}
                other = ([row for row in compare[0] if row.get('approach') in shown],
                         compare[1], compare[2])
                made += _figure(
                    [other, own], cfg, float(qmult), block,
                    directory / f'{stem}_join_order_{tag}', mean_key, std_key,
                    ylabel, ylim, reference)
    return 0 if made else 1


def main(suite: str, suite_dir: Path, argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default=str(Path(suite_dir) / 'config_stochastic.yaml'))
    args = parser.parse_args(argv)
    return plot_from_config(args.config, suite)
