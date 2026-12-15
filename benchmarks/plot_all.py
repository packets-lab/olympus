#!/usr/bin/env python3
"""Regenerate every aggregate plot from saved ``benchmarks`` results.

Plots the stochastic results by default; ``--deterministic`` plots data/.
"""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.aggregate_plots import plot_responsiveness_aggregates
from benchmarks.bandwidth.plot import plot_from_config as plot_bandwidth
from benchmarks.staggered_plot import plot_from_config as plot_staggered
from benchmarks.responsiveness_loss.plot import plot_from_config as plot_loss_comparison
from benchmarks.efficiency.plot import plot_from_config as plot_efficiency
from benchmarks.inter.plot import plot_from_config as plot_inter
from benchmarks.intra.plot import plot_from_config as plot_intra
from benchmarks.common import _bench_cfg, _collect_output_rows, _write_root_outputs
from benchmarks.aggregate_plots import _config_output


HERE = Path(__file__).resolve().parent


def plot_responsiveness_loss(config_path: str) -> int:
    """Lossy-trace CDFs, then their overlay on the loss-free CDFs."""
    own = plot_responsiveness_aggregates(config_path)
    return plot_loss_comparison(config_path) or own


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--deterministic', action='store_true',
        help="plot each suite's config.yaml results instead of the default "
             'config_stochastic.yaml ones')
    args = parser.parse_args(argv)
    variant = 'config.yaml' if args.deterministic else 'config_stochastic.yaml'
    jobs = [
        ('inter-rtt', plot_inter, ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'config.yaml'),
        ('intra-rtt', plot_intra, ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / 'config.yaml'),
        ('efficiency', plot_efficiency, ROOT / 'olympus' / 'configs' / 'benchmarks' / 'efficiency' / 'config.yaml'),
        (
            'responsiveness', plot_responsiveness_aggregates,
            ROOT / 'olympus' / 'configs' / 'benchmarks' / 'responsiveness' / 'config.yaml',
        ),
        ('bandwidth', plot_bandwidth, ROOT / 'olympus' / 'configs' / 'benchmarks' / 'bandwidth' / 'config.yaml'),
        (
            'responsiveness-loss', plot_responsiveness_loss,
            ROOT / 'olympus' / 'configs' / 'benchmarks' / 'responsiveness_loss' / 'config.yaml',
        ),
        *(
            (suite.replace('_', '-'),
             lambda config, suite=suite: plot_staggered(config, suite),
             ROOT / 'olympus' / 'configs' / 'benchmarks' / 'intra' / suite / 'config.yaml')
            for suite in ('three_flow', 'four_flow', 'five_flow')
        ),
        (
            'inter-five-flow',
            lambda config: plot_staggered(config, 'inter_five_flow'),
            ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'five_flow' / 'config.yaml',
        ),
        (
            'inter-five-flow-inverse',
            lambda config: plot_staggered(config, 'inter_five_flow_inverse'),
            ROOT / 'olympus' / 'configs' / 'benchmarks' / 'inter' / 'five_flow_inverse' / 'config.yaml',
        ),
    ]
    jobs = [(name, plotter, config.with_name(variant))
            for name, plotter, config in jobs]
    failures = []
    for name, plotter, config in jobs:
        try:
            if name not in ('responsiveness', 'responsiveness-loss'):
                cfg, output = _config_output(str(config))
                # Per-approach metrics are the source of truth; repair missing
                # or stale root summaries without running network experiments.
                if _collect_output_rows(str(output)):
                    _write_root_outputs(str(output), _bench_cfg(cfg))
            if plotter(str(config)):
                failures.append(name)
        except Exception as exc:
            print(f'[benchmarks] {name} failed: {exc}', flush=True)
            failures.append(name)
    if failures:
        print('[benchmarks] unavailable/failed: ' + ', '.join(failures), flush=True)
        return 1
    print('[benchmarks] all aggregate plots generated', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
