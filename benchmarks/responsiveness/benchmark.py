#!/usr/bin/env python3
"""Run discrete-RTT responsiveness traces with a 1-BDP queue.

The established responsiveness runner owns trial execution and plotting but
accepts one queue multiplier per invocation. This adapter materializes one
temporary, fully resolved 1-BDP config. Results live beneath ``data/qmult1``.
"""

import argparse
import copy
import os
from pathlib import Path
import random
import sys
import tempfile

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.responsiveness import runner as base


def _tag(value: float) -> str:
    return f'{float(value):g}'.replace('.', 'p')


def _sample_schedule(run_number: int, bench: dict) -> dict:
    """Generate a seeded trace whose RTTs come only from rtt_ms_values."""
    values = [int(value) for value in bench.get('rtt_ms_values') or []]
    if not values:
        return base._BIG_ORIGINAL_SAMPLE_SCHEDULE(run_number, bench)

    seed = int(bench.get('seed_offset', 0)) + int(run_number)
    rng = random.Random(seed)
    duration = int(bench['duration_s'])
    interval = int(bench['change_interval_s'])
    bw_min = int(bench['bw_min_mbps'])
    bw_max = int(bench['bw_max_mbps'])

    def draw() -> dict:
        return {'bw': rng.randint(bw_min, bw_max), 'delay': rng.choice(values)}

    initial = draw()
    changes = [
        {'t': t_s, **draw()}
        for t_s in range(interval, duration, interval)
    ]
    _add_loss([initial] + changes, seed, bench)
    return {
        'seed': seed,
        'initial': initial,
        'changes': changes,
        'rows': [{'t': 0, **initial}] + changes,
    }


def _loss_range(bench: dict):
    """Return (low, high) random loss in percent, or None when loss is off."""
    value = bench.get('loss_pct_range')
    if value is None:
        return None
    low, high = (float(item) for item in value)
    if not 0.0 <= low <= high <= 100.0:
        raise SystemExit(
            '[big_responsiveness] loss_pct_range must satisfy 0 <= low <= high <= 100')
    return low, high


def _add_loss(entries: list, seed: int, bench: dict) -> None:
    """Give every trace step a uniform random loss, drawn after the trace.

    Loss uses its own seeded stream, so the bandwidth and RTT draws above
    are untouched: a loss config with the same seeds replays exactly the
    loss-free benchmark's traces, adding only the loss.
    """
    bounds = _loss_range(bench)
    if bounds is None:
        return
    rng = random.Random(int(bench.get('loss_seed_offset', 1_000_000)) + seed)
    for entry in entries:
        entry['loss'] = round(rng.uniform(*bounds), 3)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run dynamic RTT responsiveness at every configured queue size.')
    parser.add_argument('--config', default=str((Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/responsiveness' / 'config_stochastic.yaml')))
    parser.add_argument('--approach', action='append', default=[])
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


def _resolved_config(config_path: str) -> tuple:
    cfg = base._load_benchmark_config(config_path)
    cfg.pop('approaches_config', None)
    cfg.pop('_approaches_config_path', None)
    bench = cfg.setdefault('benchmark', {})
    multipliers = [float(value) for value in bench.pop('bdp_multipliers', [1])]
    if multipliers != [1.0]:
        raise SystemExit('[big_responsiveness] only a 1 BDP queue is supported')
    values = [int(value) for value in bench.get('rtt_ms_values') or []]
    if not values:
        raise SystemExit('[big_responsiveness] rtt_ms_values must not be empty')
    if values != sorted(set(values)):
        raise SystemExit(
            '[big_responsiveness] rtt_ms_values must be unique and increasing')
    _loss_range(bench)
    output_root = Path(str(cfg.get('output_root', 'data')))
    if not output_root.is_absolute():
        output_root = Path(config_path).resolve().parent / output_root
    return cfg, multipliers, output_root


def main(argv=None) -> int:
    args = _parse_args(argv)
    config_path = os.path.abspath(args.config)
    cfg, multipliers, output_root = _resolved_config(config_path)

    if not hasattr(base, '_BIG_ORIGINAL_SAMPLE_SCHEDULE'):
        base._BIG_ORIGINAL_SAMPLE_SCHEDULE = base._sample_schedule
    base._sample_schedule = _sample_schedule

    original_argv = sys.argv[:]
    try:
        with tempfile.TemporaryDirectory(prefix='olympus_big_responsiveness_') as tmp:
            for multiplier in multipliers:
                derived = copy.deepcopy(cfg)
                derived['output_root'] = str(
                    output_root / f'qmult{_tag(multiplier)}')
                derived['benchmark']['bdp_mult'] = multiplier
                path = Path(tmp) / f'qmult{_tag(multiplier)}.yaml'
                with path.open('w') as handle:
                    yaml.safe_dump(derived, handle, sort_keys=False)

                delegated = ['benchmark.py', '--config', str(path)]
                for approach in args.approach:
                    delegated.extend(['--approach', approach])
                if args.plot_only:
                    delegated.append('--plot-only')
                if args.dry_run:
                    delegated.append('--dry-run')
                print(
                    f'[big_responsiveness] queue={multiplier:g}x BDP '
                    f'output={derived["output_root"]}',
                    flush=True,
                )
                sys.argv = delegated
                base.main()
    finally:
        sys.argv = original_argv
    if not args.dry_run and not base._as_bool(
            (cfg.get('benchmark') or {}).get('plots', True), True):
        base._restore_sudo_user_ownership(str(output_root))
        return 0
    if not args.dry_run:
        from benchmarks.aggregate_plots import (
            plot_responsiveness_aggregates, plot_responsiveness_cdfs)
        plot = (plot_responsiveness_cdfs if cfg.get('aggregate_plot_mode') == 'cdf'
                else plot_responsiveness_aggregates)
        result = plot(config_path)
        if cfg.get('loss_free_config'):
            # Lossy traces: also overlay each model's loss-free CDFs.
            from benchmarks.responsiveness_loss.plot import plot_from_config
            result = plot_from_config(config_path) or result
        base._restore_sudo_user_ownership(str(output_root))
        return result
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
