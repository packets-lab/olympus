#!/usr/bin/env python3
"""Run the five-flow inter-RTT sweep: the shortest RTT joins first."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import run


SUITE = 'inter_five_flow'


def _plot(config_path: str) -> int:
    from benchmarks.inter.five_flow.plot import plot_from_config
    return plot_from_config(config_path)


def main(argv=None) -> int:
    config = str((Path(__file__).resolve().parents[3] / 'olympus/configs/benchmarks/inter/five_flow' / 'config_stochastic.yaml'))
    return run(config, SUITE, _plot, argv)


if __name__ == '__main__':
    raise SystemExit(main())
