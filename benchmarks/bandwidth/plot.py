#!/usr/bin/env python3
"""Plot mean goodput fairness against bandwidth, with between-run deviations."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.plot_views import plot_views, save_plot_view
from benchmarks import paper_style as style
from benchmarks.common import _load_config, _read_rows
from benchmarks.inter.plot import _approach_cfg, _approach_order, _legend
import matplotlib.pyplot as plt


def plot_from_config(config_path: str, equidistant_x: bool = False,
                     model=None) -> int:
    path = Path(config_path).resolve()
    cfg = _load_config(str(path))
    output = Path(cfg.get('output_root', 'data'))
    if not output.is_absolute():
        output = path.parent / output
    rows = [row for row in _read_rows(str(output / 'summary.csv'))
            if row.get('suite') == 'bandwidth'
            and int(float(row.get('runs_completed') or 0))
            == int(float(row.get('runs_expected') or 0)) > 0]
    if not rows:
        print(f'[bandwidth_plot] no complete bandwidth cells at {output / "summary.csv"}')
        return 1
    bench = cfg['benchmark']
    approach_cfg = _approach_cfg(cfg)
    threshold = float(cfg.get('rtt_underutilization_fraction', 0.90))
    style.use_science()
    made = 0
    for directory, subset in plot_views(cfg, rows, output / 'figures'):
        if model and directory != output / model:
            continue
        approaches = _approach_order(cfg, subset)
        for queue in bench['bandwidth']['bdp_multipliers']:
            fig, ax = plt.subplots(figsize=(6.0, 3.4))
            # Equidistant: each tested bandwidth gets one evenly spaced slot,
            # in increasing order, labelled with its value.
            slots = sorted({float(row['bandwidth_mbps']) for row in subset
                            if float(row['bdp_multiplier']) == float(queue)})
            xpos = ({bw: i for i, bw in enumerate(slots)}.get if equidistant_x
                    else (lambda bw: bw))
            drew = False
            for index, approach in enumerate(approaches):
                points = sorted((row for row in subset
                                 if row['approach'] == approach
                                 and float(row['bdp_multiplier']) == float(queue)),
                                key=lambda row: float(row['bandwidth_mbps']))
                if not points:
                    continue
                x = [xpos(float(row['bandwidth_mbps'])) for row in points]
                y = [float(row['goodput_ratio_total_mean']) for row in points]
                errors = [float(row['goodput_ratio_total_std']) for row in points]
                color, _, label = style.style_for(
                    approach_cfg.get(approach, {'plot_label': approach}), index)
                style.plot_line_with_band(ax, x, y, errors, color, label)
                ax.plot(x, y, linestyle='none', marker='o', markersize=2, color=color)
                low = [row for row in points if float(row['mean_total_goodput_mbps'])
                       < threshold * float(row['bandwidth_mbps'])]
                if low:
                    label = f'Aggregate goodput $< {100 * threshold:g}$\\% of capacity'
                    if label in ax.get_legend_handles_labels()[1]:
                        label = '_nolegend_'
                    ax.scatter([xpos(float(row['bandwidth_mbps'])) for row in low],
                               [float(row['goodput_ratio_total_mean']) for row in low],
                               s=14, color='#D62728', edgecolors='white',
                               linewidths=0.35, zorder=5, label=label)
                drew = True
            if not drew:
                plt.close(fig)
                continue
            ax.set(xlabel='Bandwidth (Mbps)', ylabel='Goodput Ratio (min / max)',
                   ylim=(-0.1, 1.1))
            if equidistant_x:
                ax.set_xticks(range(len(slots)))
                ax.set_xticklabels([f'{bw:g}' for bw in slots], fontsize=6)
                ax.minorticks_off()
                ax.set_xlim(-0.5, len(slots) - 0.5)
            ax.set_title(f'RTT {bench["rtt_ms_values"][0]:g} ms; '
                         f'queue {float(queue):g} BDP', fontsize=8)
            if not (cfg.get('legend_layout')
                    and style.top_legend(fig, ax, cfg['legend_layout'], approach_cfg)):
                _legend(fig, ax, len(approaches), inside=not equidistant_x)
            target = directory / f'goodput_ratio_bandwidth_qmult{float(queue):g}'
            save_plot_view(fig, target, subset)
            print(f'[bandwidth_plot] wrote {target}.pdf', flush=True)
            made += 1
    return 0 if made else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str((Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/bandwidth' / 'config_stochastic.yaml')))
    parser.add_argument('--equidistant-x', action='store_true',
                        help='space tested bandwidths evenly, in order, labelled by value')
    parser.add_argument('--model', help='only redraw this model\'s per-model view')
    args = parser.parse_args(argv)
    return plot_from_config(args.config, args.equidistant_x, args.model)


if __name__ == '__main__':
    raise SystemExit(main())
