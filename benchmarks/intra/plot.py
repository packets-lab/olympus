#!/usr/bin/env python3
"""Render the intra-RTT figures in Mihai Mazilu's IFIP style.

Per BDP multiplier this emits a goodput-ratio figure,
matching ``aggregate_plots/figure_intra_rtt/plot_intra_rtt_goodput_ratio.py``
from the mininettestbed paper repo.
"""

import argparse
import csv
import os
from pathlib import Path
import sys

from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.plot_views import plot_views, save_plot_view
from benchmarks.rtt_utilization import (
    mark_underutilization, utilization_options,
)
from benchmarks import paper_style as style
from benchmarks.common import (
    SUMMARY_FIELDS,
    _bench_cfg,
    _load_config,
    _summaries,
    _write_rows,
)
import matplotlib.pyplot as plt


SUITE = 'intra_rtt'


def _read_csv(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def _approach_order(cfg: dict, rows: list) -> list:
    present = {row.get('approach') for row in rows}
    ordered = []
    for raw in cfg.get('approaches') or []:
        key = str(raw.get('data_folder') or raw.get('name') or '')
        if key in present and key not in ordered:
            ordered.append(key)
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def _approach_cfg(cfg: dict) -> dict:
    out = {}
    for raw in cfg.get('approaches') or []:
        key = str(raw.get('data_folder') or raw.get('name') or '')
        out[key] = raw
    return out


def _series(rows: list, approach: str, qmult: float, mean_key: str,
            std_key: str) -> tuple:
    subset = [row for row in rows
              if row.get('suite') == SUITE and row.get('approach') == approach
              and style.finite(row.get('bdp_multiplier')) == float(qmult)]
    subset.sort(key=lambda row: style.finite(row.get('rtt_ms')))
    x, y, e = [], [], []
    for row in subset:
        yv = style.finite(row.get(mean_key))
        if yv != yv:  # NaN (metric not recorded for this cell)
            continue
        x.append(style.finite(row.get('rtt_ms')))
        y.append(yv)
        e.append(style.finite(row.get(std_key), 0.0))
    return x, y, e


def _legend(fig, ax, ncol: int, inside: bool = False) -> None:
    handles, labels = ax.get_legend_handles_labels()
    handles = [h[0] if isinstance(h, (list, tuple)) else h for h in handles]
    if handles:
        if inside:
            ax.legend(
                handles, labels, ncol=1,
                loc='best', frameon=True, framealpha=0.72, fontsize=5.5,
                columnspacing=0.7, handlelength=1.6, handletextpad=0.4)
            return
        fig.legend(handles, labels, ncol=ncol or len(handles),
                   loc='upper center', bbox_to_anchor=(0.5, 1.10),
                   frameon=False, fontsize=7, columnspacing=0.8,
                   handlelength=2.0, handletextpad=0.5)


def _figure(rows: list, approaches: list, approach_cfg: dict, qmult: float,
            mean_key: str, std_key: str, ylabel: str, figure_stem: Path,
            ylim=None, plain_lines: bool = False, utilization=None,
            legend_layout: dict = None) -> bool:
    figsize = (6.0, 3.4) if plain_lines else (4, 1.2)
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
    drew = False
    for index, approach in enumerate(approaches):
        x, y, e = _series(rows, approach, qmult, mean_key, std_key)
        if not x:
            continue
        color, marker, label = style.style_for(
            approach_cfg.get(approach, {'plot_label': approach}), index)
        if plain_lines:
            style.plot_line_with_band(ax, x, y, e, color, label)
        else:
            style.plot_points(ax, x, y, e, marker, color, label)
        if utilization is not None:
            mark_underutilization(ax, rows, SUITE, approach, qmult,
                                  utilization, mean_key=mean_key)
        drew = True
    if not drew:
        plt.close(fig)
        return False
    ax.set(yscale='linear', xlabel='RTT (ms)', ylabel=ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
    if not (legend_layout
            and style.top_legend(fig, ax, legend_layout, approach_cfg)):
        _legend(fig, ax, ncol=len(approaches), inside=plain_lines)
    save_plot_view(fig, figure_stem, rows)
    print(f'[intra_plot] wrote {figure_stem}.pdf')
    return True


def plot_from_config(config_path: str) -> int:
    config_path = os.path.abspath(config_path)
    cfg = _load_config(config_path)
    output_root = Path(str(cfg.get('output_root', 'data')))
    if not output_root.is_absolute():
        output_root = Path(config_path).parent / output_root
    rows = _read_csv(output_root / 'summary.csv')
    metric_rows = _read_csv(output_root / 'metrics.csv')
    if metric_rows:
        # Rebuild derived delay metrics from saved client RTT samples. This
        # also repairs summaries produced by older runs without rerunning them.
        rows = _summaries(metric_rows, _bench_cfg(cfg))
        _write_rows(str(output_root / 'summary.csv'), SUMMARY_FIELDS, rows)
    if not rows:
        print(f'[intra_plot] no summary data at {output_root / "summary.csv"}')
        return 1

    style.use_science()
    is_big = Path(config_path).resolve().parents[1].name == 'benchmarks'
    for figure_dir, rows in plot_views(cfg, rows, output_root / 'figures'):
        approaches = _approach_order(cfg, rows)
        approach_cfg = _approach_cfg(cfg)
        qmults = list(cfg.get('benchmark', {}).get('intra_rtt', {})
                      .get('bdp_multipliers', [1]))

        for qmult in qmults:
            tag = f'{float(qmult):g}'
            _figure(rows, approaches, approach_cfg, float(qmult),
                    'goodput_ratio_total_mean', 'goodput_ratio_total_std',
                    'Goodput Ratio', figure_dir / f'goodput_ratio_intra_rtt_{tag}',
                    ylim=[-0.1, 1.1], plain_lines=is_big,
                    utilization=utilization_options(cfg) if is_big else None,
                    legend_layout=cfg.get('legend_layout'))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str((Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/intra' / 'config.yaml')))
    args = parser.parse_args(argv)
    return plot_from_config(args.config)


if __name__ == '__main__':
    raise SystemExit(main())
