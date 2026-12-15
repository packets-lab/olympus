#!/usr/bin/env python3
"""Run the two-flow, 40-ms bandwidth sweep with five trials per point."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import run


def _plot(config_path: str) -> int:
    from benchmarks.bandwidth.plot import plot_from_config
    return plot_from_config(config_path)


def main(argv=None) -> int:
    config = str((Path(__file__).resolve().parents[2] / 'olympus/configs/benchmarks/bandwidth' / 'config_stochastic.yaml'))
    return run(config, 'bandwidth', _plot, argv)


if __name__ == '__main__':
    raise SystemExit(main())
